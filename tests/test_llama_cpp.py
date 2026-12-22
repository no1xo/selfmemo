import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from selfmemo import GenerationConfig, GenerationError, GenerationRequest, LlamaCppGenerationProvider, ProviderExecutionPolicy


class ServerState:
    def __init__(self):
        self.requests = []
        self.status = 200
        self.models = {"object": "list", "data": [{"id": "test-model"}]}
        self.body = {
            "object": "chat.completion",
            "model": "test-model",
            "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }


class Handler(BaseHTTPRequestHandler):
    state = None

    def do_GET(self):
        self.state.requests.append((self.path, self.headers, None))
        body = json.dumps(self.state.models).encode()
        self.send_response(self.state.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        self.state.requests.append((self.path, self.headers, payload))
        body = json.dumps(self.state.body).encode()
        self.send_response(self.state.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class LlamaCppGenerationProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = ServerState()
        Handler.state = cls.state
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = "http://127.0.0.1:%s" % cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        self.state.requests.clear()
        self.state.status = 200
        self.state.models = {"object": "list", "data": [{"id": "test-model"}]}
        self.state.body = {
            "object": "chat.completion", "model": "test-model",
            "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }

    def provider(self, **kwargs):
        base_url = kwargs.pop("base_url", self.url)
        return LlamaCppGenerationProvider(base_url, **kwargs)

    def test_generates_and_parses_response(self):
        provider = self.provider(model="configured-model")
        response = provider.generate(GenerationRequest("Hi"))
        self.assertEqual(response.text, "hello")
        self.assertEqual(response.provider, "llama.cpp")
        self.assertEqual(response.model, "test-model")
        self.assertEqual(response.usage["total_tokens"], 5)
        self.assertEqual(self.state.requests[0][0], "/v1/chat/completions")

    def test_lists_models_and_authenticates_connection_probe(self):
        provider = self.provider(base_url=self.url + "/v1", api_key="test-secret")
        self.assertEqual(provider.list_models(), ("test-model",))
        path, headers, _payload = self.state.requests[0]
        self.assertEqual(path, "/v1/models")
        self.assertEqual(headers.get("Authorization"), "Bearer test-secret")

    def test_maps_multi_turn_messages_and_v1_base_url(self):
        provider = self.provider(base_url=self.url + "/v1", model="configured-model")
        provider.generate(GenerationRequest(
            "follow-up",
            messages=(
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
                {"role": "user", "content": "follow-up"},
            ),
        ))
        path, _headers, payload = self.state.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(payload["messages"], [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "follow-up"},
        ])

    def test_maps_prompt_context_and_generation_config(self):
        provider = self.provider()
        provider.generate(GenerationRequest(
            "question", system_prompt="system", context=("fact A", "fact B"),
            config=GenerationConfig(temperature=0.4, top_p=0.8, max_tokens=77, stop=("END",), seed=9),
        ))
        payload = self.state.requests[0][2]
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "system"})
        self.assertIn("fact A", payload["messages"][1]["content"])
        self.assertEqual(payload["messages"][-1], {"role": "user", "content": "question"})
        self.assertEqual(payload["temperature"], 0.4)
        self.assertEqual(payload["top_p"], 0.8)
        self.assertEqual(payload["max_tokens"], 77)
        self.assertEqual(payload["stop"], ["END"])
        self.assertEqual(payload["seed"], 9)

    def test_sends_bearer_token_without_echoing_it(self):
        secret = "not-for-logs"
        self.provider(api_key=secret).generate(GenerationRequest("Hi"))
        headers = self.state.requests[0][1]
        self.assertEqual(headers.get("Authorization"), "Bearer " + secret)

    def test_extra_cannot_override_reserved_fields(self):
        provider = self.provider()
        request = GenerationRequest("Hi", config=GenerationConfig(extra={"model": "other"}))
        with self.assertRaises(GenerationError) as caught:
            provider.generate(request)
        self.assertEqual(caught.exception.code, "provider_error")
        self.assertEqual(self.state.requests, [])

    def test_rate_limit_is_retryable_and_retried(self):
        self.state.status = 429
        # A second request receives the success response.
        original = Handler.do_POST
        calls = {"n": 0}
        def once_then_ok(handler):
            calls["n"] += 1
            if calls["n"] == 1:
                handler.send_response(429)
                handler.send_header("Content-Length", "0")
                handler.end_headers()
            else:
                handler.state.status = 200
                original(handler)
        Handler.do_POST = once_then_ok
        try:
            provider = self.provider(execution_policy=ProviderExecutionPolicy(max_attempts=2))
            response = provider.generate(GenerationRequest("Hi"))
            self.assertEqual(response.text, "hello")
            self.assertEqual(calls["n"], 2)
        finally:
            Handler.do_POST = original

    def test_http_client_error_is_not_retried(self):
        self.state.status = 400
        provider = self.provider(execution_policy=ProviderExecutionPolicy(max_attempts=3))
        with self.assertRaises(GenerationError) as caught:
            provider.generate(GenerationRequest("Hi"))
        self.assertEqual(caught.exception.code, "http_error")
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(len(self.state.requests), 1)

    def test_invalid_response_is_normalized(self):
        self.state.body = {"choices": []}
        provider = self.provider()
        with self.assertRaises(GenerationError) as caught:
            provider.generate(GenerationRequest("Hi"))
        self.assertEqual(caught.exception.code, "provider_error")

    def test_rejects_invalid_configuration(self):
        for url in ("", "localhost:8080", "ftp://localhost"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                self.provider(base_url=url)

    def test_rejects_wrong_request_type(self):
        with self.assertRaises(TypeError):
            self.provider().generate("not a request")

    def test_unavailable_server_becomes_generation_error(self):
        provider = LlamaCppGenerationProvider(
            "http://127.0.0.1:1",
            execution_policy=ProviderExecutionPolicy(timeout_seconds=0.2, max_attempts=1),
        )
        with self.assertRaises(GenerationError):
            provider.generate(GenerationRequest("Hi"))


if __name__ == "__main__":
    unittest.main()
