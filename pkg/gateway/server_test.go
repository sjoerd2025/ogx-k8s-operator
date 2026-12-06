/*
Copyright 2025.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package gateway_test

import (
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	llamastackclient "github.com/llamastack/llama-stack-client-go"
	"github.com/ogx-ai/ogx-k8s-operator/pkg/gateway"
	"github.com/ogx-ai/ogx-k8s-operator/pkg/ogxclient"
	"github.com/stretchr/testify/require"
)

func postJSON(t *testing.T, client *http.Client, url, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url, strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	require.NoError(t, err)
	return resp
}

func getURL(t *testing.T, client *http.Client, url string) *http.Response {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, url, nil)
	require.NoError(t, err)
	resp, err := client.Do(req)
	require.NoError(t, err)
	return resp
}

func TestGateway_OGXClientInteroperabilityAndConfigLoading(t *testing.T) {
	t.Setenv("TEST_OPENAI_KEY", "sk-secret-key-1234567890abcdef")

	yamlCfg := `
version: "2"
server:
  host: "127.0.0.1"
  port: 8321
providers:
  inference:
    - provider_id: primary-openai
      provider_type: remote::openai
      config:
        base_url: http://127.0.0.1:18080/v1
        api_key: ${env.TEST_OPENAI_KEY}
registered_resources:
  models:
    - model_id: gpt-4o-mini
      provider_id: primary-openai
      model_type: llm
`
	var cfg gateway.Config
	require.NoError(t, gateway.LoadStackConfigYAML([]byte(yamlCfg), &cfg))
	require.Equal(t, "127.0.0.1:8321", cfg.ListenAddr)
	require.Len(t, cfg.Providers, 1)
	require.Equal(t, "sk-secret-key-1234567890abcdef", cfg.Providers[0].APIKey)
	require.Equal(t, "********", cfg.Providers[0].RawConfig["api_key"])

	srv := httptest.NewServer(gateway.NewServer(cfg, nil).Handler())
	t.Cleanup(srv.Close)

	// Verify real ogx-client-go SDK interoperability via pkg/ogxclient
	client := ogxclient.New(srv.URL, srv.Client())

	health, err := client.GetHealth(t.Context())
	require.NoError(t, err)
	require.Equal(t, llamastackclient.HealthInfoStatusOk, health)

	version, err := client.GetVersion(t.Context())
	require.NoError(t, err)
	require.Equal(t, gateway.DefaultVersion, version)

	providers, err := client.GetProviders(t.Context())
	require.NoError(t, err)
	require.Len(t, providers, 1)
	require.Equal(t, "primary-openai", providers[0].ProviderID)
	require.Equal(t, "remote::openai", providers[0].ProviderType)
	require.Equal(t, "OK", providers[0].Health.Status)
	require.NotContains(t, string(providers[0].Config.Raw), "sk-secret-key")
}

func TestGateway_ChatCompletionsWithPrivacyRedactionAndRestore(t *testing.T) {
	t.Parallel()

	var upstreamReceivedBody string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		upstreamReceivedBody = string(body)

		// Echo back the redacted placeholders so we can verify restoration!
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{
			"id": "chatcmpl-1",
			"object": "chat.completion",
			"model": "llama-3.3-70b",
			"choices": [{
				"index": 0,
				"message": {
					"role": "assistant",
					"content": "Contact [REDACTED_EMAIL_1] at [REDACTED_IPV4_1] using [REDACTED_API_KEY_1]"
				},
				"finish_reason": "stop"
			}]
		}`)
	}))
	t.Cleanup(upstream.Close)

	gw := httptest.NewServer(gateway.NewServer(gateway.Config{
		PrivacyRedact: true,
		Providers: []gateway.ProviderEntry{
			{API: "inference", ProviderID: "vllm", ProviderType: "remote::vllm", BaseURL: upstream.URL},
		},
	}, upstream.Client()).Handler())
	t.Cleanup(gw.Close)

	reqBody := `{
		"model": "vllm/llama-3.3-70b",
		"messages": [{"role": "user", "content": "Email alice@example.com on 10.24.0.8 with key sk-proj-AbCdEf1234567890xyz"}]
	}`
	resp := postJSON(t, gw.Client(), gw.URL+"/v1/chat/completions", reqBody)
	defer func() { _ = resp.Body.Close() }()

	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, "vllm", resp.Header.Get("X-Ogx-Provider"))
	require.Equal(t, "3", resp.Header.Get("X-Ogx-Redacted-Count"))

	// Upstream MUST NOT have seen any raw PII or secret
	require.NotContains(t, upstreamReceivedBody, "alice@example.com")
	require.NotContains(t, upstreamReceivedBody, "10.24.0.8")
	require.NotContains(t, upstreamReceivedBody, "sk-proj-AbCdEf1234567890xyz")
	require.Contains(t, upstreamReceivedBody, "[REDACTED_EMAIL_1]")
	require.Contains(t, upstreamReceivedBody, "[REDACTED_IPV4_1]")
	require.Contains(t, upstreamReceivedBody, "[REDACTED_API_KEY_1]")

	// Caller MUST receive restored original values
	respBytes, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Contains(t, string(respBytes), "Contact alice@example.com at 10.24.0.8 using sk-proj-AbCdEf1234567890xyz")
}

func TestGateway_StreamingChatAndPrivacyRestore(t *testing.T) {
	t.Parallel()

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"Hi [REDACTED_EMAIL_1]\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(upstream.Close)

	gw := httptest.NewServer(gateway.NewServer(gateway.Config{
		PrivacyRedact: true,
		Providers: []gateway.ProviderEntry{
			{API: "inference", ProviderID: "vllm", ProviderType: "remote::vllm", BaseURL: upstream.URL},
		},
	}, upstream.Client()).Handler())
	t.Cleanup(gw.Close)

	reqBody := `{"model":"llama3","stream":true,"messages":[{"role":"user","content":"My email is bob@ogx.io"}]}`
	resp := postJSON(t, gw.Client(), gw.URL+"/v1/chat/completions", reqBody)
	defer func() { _ = resp.Body.Close() }()

	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Contains(t, resp.Header.Get("Content-Type"), "text/event-stream")

	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Contains(t, string(body), "Hi bob@ogx.io")
	require.Contains(t, string(body), "[DONE]")
}

func TestGateway_AnthropicTranslation(t *testing.T) {
	t.Parallel()

	var gotPath, gotAPIKey, gotVersion string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotAPIKey = r.Header.Get("X-Api-Key")
		gotVersion = r.Header.Get("Anthropic-Version")
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{
			"id": "msg_123",
			"model": "claude-sonnet-4-20250514",
			"content": [{"type": "text", "text": "Hello from Claude!"}],
			"stop_reason": "end_turn",
			"usage": {"input_tokens": 12, "output_tokens": 5}
		}`)
	}))
	t.Cleanup(upstream.Close)

	gw := httptest.NewServer(gateway.NewServer(gateway.Config{
		Providers: []gateway.ProviderEntry{
			{API: "inference", ProviderID: "claude", ProviderType: "remote::anthropic", BaseURL: upstream.URL, APIKey: "ant-test-key"},
		},
	}, upstream.Client()).Handler())
	t.Cleanup(gw.Close)

	reqBody := `{"model":"claude/claude-sonnet-4-20250514","messages":[{"role":"system","content":"Be brief"},{"role":"user","content":"Hi"}]}`
	resp := postJSON(t, gw.Client(), gw.URL+"/v1/chat/completions", reqBody)
	defer func() { _ = resp.Body.Close() }()

	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, "/v1/messages", gotPath)
	require.Equal(t, "ant-test-key", gotAPIKey)
	require.Equal(t, "2023-06-01", gotVersion)

	var decoded map[string]any
	require.NoError(t, json.NewDecoder(resp.Body).Decode(&decoded))
	require.Equal(t, "chat.completion", decoded["object"])
	choices, ok := decoded["choices"].([]any)
	require.True(t, ok)
	firstChoice, ok := choices[0].(map[string]any)
	require.True(t, ok)
	msg, ok := firstChoice["message"].(map[string]any)
	require.True(t, ok)
	require.Equal(t, "Hello from Claude!", msg["content"])
}

func TestGateway_CircuitBreakerFailover(t *testing.T) {
	t.Parallel()

	var primaryHits atomic.Int32
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		primaryHits.Add(1)
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"error":"overloaded"}`)
	}))
	t.Cleanup(primary.Close)

	backup := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"ok","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"from backup"}}]}`)
	}))
	t.Cleanup(backup.Close)

	gw := httptest.NewServer(gateway.NewServer(gateway.Config{
		TripThreshold:   1,
		CircuitCooldown: 10 * time.Second,
		Providers: []gateway.ProviderEntry{
			{API: "inference", ProviderID: "primary", ProviderType: "remote::vllm", BaseURL: primary.URL},
			{API: "inference", ProviderID: "backup", ProviderType: "remote::vllm", BaseURL: backup.URL},
		},
	}, backup.Client()).Handler())
	t.Cleanup(gw.Close)

	// First call hits primary (503 -> trips circuit) and fails over to backup
	reqBody := `{"model":"llama3","messages":[{"role":"user","content":"ping"}]}`
	resp1 := postJSON(t, gw.Client(), gw.URL+"/v1/chat/completions", reqBody)
	_ = resp1.Body.Close()
	require.Equal(t, http.StatusOK, resp1.StatusCode)
	require.Equal(t, "backup", resp1.Header.Get("X-Ogx-Provider"))
	require.Equal(t, int32(1), primaryHits.Load())

	// Second call skips tripped primary completely
	resp2 := postJSON(t, gw.Client(), gw.URL+"/v1/chat/completions", reqBody)
	_ = resp2.Body.Close()
	require.Equal(t, http.StatusOK, resp2.StatusCode)
	require.Equal(t, "backup", resp2.Header.Get("X-Ogx-Provider"))
	require.Equal(t, int32(1), primaryHits.Load())
}

func TestGateway_ResponsesFilesVectorStoresAndAuth(t *testing.T) {
	t.Parallel()

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"cmpl","object":"chat.completion","model":"llama-3.3-70b","choices":[{"message":{"role":"assistant","content":"Summary ready"}}]}`)
	}))
	t.Cleanup(upstream.Close)

	gw := httptest.NewServer(gateway.NewServer(gateway.Config{
		APIKey: "gw-secret-token",
		Providers: []gateway.ProviderEntry{
			{API: "inference", ProviderID: "vllm", ProviderType: "remote::vllm", BaseURL: upstream.URL},
		},
	}, upstream.Client()).Handler())
	t.Cleanup(gw.Close)

	// Unauthenticated /v1/models fails, /v1/health succeeds
	unauthResp := getURL(t, gw.Client(), gw.URL+"/v1/models")
	_ = unauthResp.Body.Close()
	require.Equal(t, http.StatusUnauthorized, unauthResp.StatusCode)

	healthResp := getURL(t, gw.Client(), gw.URL+"/v1/health")
	_ = healthResp.Body.Close()
	require.Equal(t, http.StatusOK, healthResp.StatusCode)

	// POST /v1/responses -> GET -> DELETE
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, gw.URL+"/v1/responses",
		strings.NewReader(`{"model":"llama-3.3-70b","input":"Summarize OGX"}`))
	require.NoError(t, err)
	req.Header.Set("Authorization", "Bearer gw-secret-token")
	req.Header.Set("Content-Type", "application/json")

	res, err := gw.Client().Do(req)
	require.NoError(t, err)
	var stored gateway.StoredResponse
	require.NoError(t, json.NewDecoder(res.Body).Decode(&stored))
	_ = res.Body.Close()
	require.Equal(t, http.StatusOK, res.StatusCode)
	require.Equal(t, "Summary ready", stored.OutputText)

	getReq, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, gw.URL+"/v1/responses/"+stored.ID, nil)
	getReq.Header.Set("Authorization", "Bearer gw-secret-token")
	getRes, err := gw.Client().Do(getReq)
	require.NoError(t, err)
	_ = getRes.Body.Close()
	require.Equal(t, http.StatusOK, getRes.StatusCode)

	// Upload file -> Create vector store -> Search
	var formBuf bytes.Buffer
	writer := multipart.NewWriter(&formBuf)
	part, err := writer.CreateFormFile("file", "guide.txt")
	require.NoError(t, err)
	_, err = io.WriteString(part, "Kubernetes Gateway API integrates kgateway and agentgateway with OGXServer.")
	require.NoError(t, err)
	require.NoError(t, writer.Close())

	upReq, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, gw.URL+"/v1/files", &formBuf)
	upReq.Header.Set("Authorization", "Bearer gw-secret-token")
	upReq.Header.Set("Content-Type", writer.FormDataContentType())
	upRes, err := gw.Client().Do(upReq)
	require.NoError(t, err)
	var uploaded gateway.StoredFile
	require.NoError(t, json.NewDecoder(upRes.Body).Decode(&uploaded))
	_ = upRes.Body.Close()
	require.Equal(t, http.StatusOK, upRes.StatusCode)
	require.Equal(t, "guide.txt", uploaded.Filename)

	vsBody, err := json.Marshal(map[string]any{"name": "docs", "file_ids": []string{uploaded.ID}})
	require.NoError(t, err)
	vsReq, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, gw.URL+"/v1/vector_stores", bytes.NewReader(vsBody))
	vsReq.Header.Set("Authorization", "Bearer gw-secret-token")
	vsReq.Header.Set("Content-Type", "application/json")
	vsRes, err := gw.Client().Do(vsReq)
	require.NoError(t, err)
	var vs gateway.VectorStoreRecord
	require.NoError(t, json.NewDecoder(vsRes.Body).Decode(&vs))
	_ = vsRes.Body.Close()
	require.Equal(t, http.StatusOK, vsRes.StatusCode)

	searchReq, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, gw.URL+"/v1/vector_stores/"+vs.ID+"/search",
		strings.NewReader(`{"query":"kgateway OGXServer"}`))
	searchReq.Header.Set("Authorization", "Bearer gw-secret-token")
	searchReq.Header.Set("Content-Type", "application/json")
	searchRes, err := gw.Client().Do(searchReq)
	require.NoError(t, err)
	var searchOut struct {
		Data []gateway.VectorSearchResult `json:"data"`
	}
	require.NoError(t, json.NewDecoder(searchRes.Body).Decode(&searchOut))
	_ = searchRes.Body.Close()
	require.Equal(t, http.StatusOK, searchRes.StatusCode)
	require.Len(t, searchOut.Data, 1)
	require.Equal(t, uploaded.ID, searchOut.Data[0].FileID)
	require.InDelta(t, 1.0, searchOut.Data[0].Score, 0.001)

	// Metrics endpoint
	metricsRes := getURL(t, gw.Client(), gw.URL+"/metrics")
	metricsBody, _ := io.ReadAll(metricsRes.Body)
	_ = metricsRes.Body.Close()
	require.Equal(t, http.StatusOK, metricsRes.StatusCode)
	require.Contains(t, string(metricsBody), "ogx_gateway_requests_total")
}
