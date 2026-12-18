import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from app import cloud_keys
from app.cloud import CloudError, OpenRouter
from app.converter_api import MINI_NAMES, MINI
from app.main import app
from app.models import ExperimentConfig

URL = '/api/cloud/openrouter'
SECRET = 'sk-or-v1-' + 'a' * 64  # synthetic
HEADERS = {'X-PromptLab': 'settings'}


class CloudTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name)/'test.bin'
        vault = patch('app.cloud_keys.vault_path', return_value=self.file)
        vault.start()
        self.addCleanup(vault.stop)
        self.http = TestClient(app, base_url="http://127.0.0.1:8090", client=("127.0.0.1", 12345))

    @unittest.skipUnless(sys.platform == 'win32','DPAPI')
    def test_secret_lifecycle(self):
        with patch('httpx.post', side_effect=AssertionError('network')):
            self.assertFalse(self.http.get(URL, headers=HEADERS).json()['configured'])
            for char in 'ab':
                key = 'sk-or-v1-' + char*64
                result = self.http.put(URL, json={'key':key}, headers=HEADERS)
                self.assertEqual(result.json(), dict(supported=True,configured=True))
                self.assertNotIn(key.encode(), self.file.read_bytes())
                self.assertEqual(cloud_keys.read_key(), key)
            result = self.http.put(URL, json={'key':'invalid'+key}, headers=HEADERS)
            self.assertEqual(result.status_code,422)
            self.assertNotIn(key,result.text)
            self.assertEqual(cloud_keys.read_key(), key)
            self.assertFalse(self.http.delete(URL,headers=HEADERS).json()['configured'])
            self.assertFalse(self.file.exists())

    def test_block_untrusted_contexts(self):
        for headers in [{},{**HEADERS,'Origin':'https://outside.example'},
                        {**HEADERS,'Host':'external.example'},{**HEADERS,'Sec-Fetch-Site':'cross-site'},
                        {**HEADERS,'Forwarded':'for=example'}]:
            response=self.http.put(URL, json={'key':SECRET}, headers=headers)
            self.assertEqual(response.status_code,403)
            self.assertNotIn(SECRET,response.text)
        self.assertFalse(self.file.exists())

    def test_container_key_lifetime_and_peer(self):
        client = TestClient(app, base_url='http://localhost:8080', client=('172.19.0.1', 1234))
        with patch.object(cloud_keys.settings, 'promptlab_container', True), \
             patch.object(cloud_keys, '_bridge_gateway', return_value='172.19.0.1'), \
             patch.object(cloud_keys, '_session_key', None), \
             patch.object(cloud_keys, 'vault_path', side_effect=AssertionError('disk')):
            other = TestClient(app, base_url='http://localhost:8080', client=('172.19.0.2', 1234))
            self.assertEqual(other.get(URL, headers=HEADERS).status_code, 403)
            self.assertEqual(client.get(URL, headers={**HEADERS, 'Origin': 'https://invalid.test'}).status_code, 403)
            self.assertEqual(client.get(URL, headers={**HEADERS, 'Forwarded': 'for=127.0.0.1'}).status_code, 403)
            self.assertEqual(client.put(URL, headers=HEADERS, json={'key':'bad'}).status_code, 422)
            saved = client.put(URL, headers=HEADERS, json={'key':SECRET})
            self.assertTrue(saved.json()['temporary'])
            self.assertNotIn(SECRET, saved.text)
            self.assertEqual(cloud_keys.read_key(), SECRET)
            self.assertFalse(client.delete(URL, headers=HEADERS).json()['configured'])
            with self.assertRaises(ValueError):
                cloud_keys.read_key()

    def test_builtin_example_needs_no_local_dataset(self):
        demo = self.http.get('/api/datasets/mini/reviews').json()
        response = self.http.post('/api/datasets/convert',
            files={'file':('reviews.csv', demo['csv'].encode())},
            data={'action':'preview', 'plan':json.dumps(demo['plan'])})
        self.assertEqual(response.json()['count'], 15)

    def test_request_guard(self):
        from fastapi import HTTPException
        cfg = SimpleNamespace(provider='openrouter',model='qwen/qwen3-8b',optimizer='none',
                              dev_size=6,test_size=6,cloud_max_requests=12)
        req = SimpleNamespace(client=SimpleNamespace(host='127.0.0.1'),headers={'host':'localhost'},
                              url=SimpleNamespace(scheme='http'))
        with patch.object(cloud_keys.settings,'promptlab_mock_ollama',False), patch.object(cloud_keys,'read_key',return_value=SECRET):
            with self.assertRaises(HTTPException):
                cloud_keys.authorize(req,cfg)
            req.headers['x-promptlab']='run-openrouter'
            cloud_keys.authorize(req,cfg)
            cfg.optimizer='manual_evolution'
            with self.assertRaises(HTTPException):
                cloud_keys.authorize(req,cfg)
            cloud_keys.authorize(req,cfg,child=True)
            cfg.model='https://other.example/key'
            with self.assertRaises(HTTPException):
                cloud_keys.authorize(req,cfg,child=True)
        self.assertEqual(ExperimentConfig.model_fields['provider'].default,'ollama')

    def test_dspy_adapter_copies_share_cap_without_credentials(self):
        import copy
        import os
        from app.dspy_runner import _configure_lm
        with patch.dict(os.environ, {'LITELLM_LOCAL_MODEL_COST_MAP':'True'}), \
             patch('socket.socket.connect', side_effect=AssertionError('network disabled')), \
             patch('app.cloud.read_key', side_effect=AssertionError('no key access')):
            import dspy
            config=SimpleNamespace(provider='openrouter',model='qwen/test',cloud_max_requests=12,
                                   temperature=0.0,max_tokens=96)
            lm, name = _configure_lm(dspy,config)
            self.assertIsInstance(lm,dspy.BaseLM)
            self.assertEqual(name,'openrouter/qwen/test')
            for other in (lm.copy(max_tokens=768),copy.deepcopy(lm)):
                self.assertIs(other.transport,lm.transport)
                self.assertNotIn('api_key',other.kwargs)
                self.assertFalse(other.cache)
            self.assertEqual(lm.copy(max_tokens=768).kwargs['max_tokens'],768)
            self.assertEqual(lm.transport.remaining,12)

    @patch('app.cloud.read_key',return_value=SECRET)
    @patch('app.cloud.httpx.post')
    def test_transport_only_no_network(self,post,read):
        opts=dict(model='example/test',prompt='test',max_tokens=10,temperature=0)
        post.return_value=Mock(status_code=200)
        post.return_value.json.return_value={'choices':[{'message':{'content':'ok'}}]}
        client=OpenRouter(1)
        self.assertEqual(client.generate(**opts).text,'ok')
        self.assertEqual(post.call_args.args[0],'https://openrouter.ai/api/v1/chat/completions')
        self.assertNotIn(SECRET,str(post.call_args.kwargs['json']))
        self.assertFalse(post.call_args.kwargs['follow_redirects'])
        with self.assertRaises(CloudError):
            client.generate(**opts)
        post.assert_called_once()
        for code in (401,402,429,500):
            post.reset_mock()
            client=OpenRouter(50)
            post.return_value=Mock(status_code=code,text=SECRET)
            for _ in range(2):
                with self.assertRaises(CloudError) as exc:
                    client.generate(**opts)
                self.assertNotIn(SECRET,str(exc.exception))
            post.assert_called_once()


@unittest.skipUnless((MINI/'settings/manifest.json').exists(),'Run scripts.russian_mini to get sample data')
class WizardTests(unittest.TestCase):
    def test_every_preset_preview(self):
        http=TestClient(app)
        entries=json.loads((MINI/'settings/manifest.json').read_text())['files']
        names = {Path(entry['file']).stem for entry in entries}
        self.assertTrue(names in (set(MINI_NAMES), set(MINI_NAMES) - {'RuCoS'}))
        self.assertEqual(names, set(http.get('/api/datasets/mini').json()))
        for entry in entries:
            name=Path(entry['file']).stem
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((MINI/entry['file']).read_bytes()).hexdigest(),entry['sha256'])
                data=http.get('/api/datasets/mini/'+name).json()
                for action in ['inspect','preview']:
                    res=http.post('/api/datasets/convert',files={'file':(name+'.csv',data['csv'].encode())},
                                  data={'action':action,'plan':json.dumps(data['plan'])})
                    self.assertEqual(res.status_code,200,res.text[:150])
                self.assertEqual(res.json()['count'],24)
                self.assertEqual(res.json()['sizes'],entry['sizes'])
                if name=='RuCoS':
                    self.assertEqual(res.json()['sizes']['test'],0)
        self.assertEqual(http.get('/api/datasets/mini/unknown').status_code,404)
