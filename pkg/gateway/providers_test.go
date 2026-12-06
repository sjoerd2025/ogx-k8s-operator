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
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/ogx-ai/ogx-k8s-operator/pkg/gateway"
	"github.com/stretchr/testify/require"
)

func TestGateway_AllOGXInferenceProvidersBaseURLAndCredentials(t *testing.T) {
	t.Parallel()

	yamlCfg := `
version: "2"
providers:
  inference:
    - provider_id: cerebras
      provider_type: remote::cerebras
      config:
        cerebras_api_key: cb-secret
    - provider_id: deepseek
      provider_type: remote::deepseek
      config:
        deepseek_api_key: ds-secret
    - provider_id: fireworks
      provider_type: remote::fireworks
      config:
        fireworks_api_key: fw-secret
    - provider_id: groq
      provider_type: remote::groq
      config:
        groq_api_key: gq-secret
    - provider_id: llama-cpp
      provider_type: remote::llama_cpp_server
      config: {}
    - provider_id: llama-compat
      provider_type: remote::llama_openai_compat
      config:
        llama_api_key: lm-secret
    - provider_id: meta
      provider_type: remote::meta
      config:
        meta_api_key: mt-secret
    - provider_id: mistral
      provider_type: remote::mistral
      config:
        mistral_api_key: ms-secret
    - provider_id: nvidia
      provider_type: remote::nvidia
      config:
        nvidia_api_key: nv-secret
    - provider_id: ollama
      provider_type: remote::ollama
      config: {}
    - provider_id: sambanova
      provider_type: remote::sambanova
      config:
        sambanova_api_key: sn-secret
    - provider_id: tei
      provider_type: remote::text_embeddings_inference
      config: {}
    - provider_id: together
      provider_type: remote::together
      config:
        together_api_key: tg-secret
    - provider_id: watsonx
      provider_type: remote::watsonx
      config:
        watsonx_api_key: wx-secret
    - provider_id: bedrock
      provider_type: remote::bedrock
      config:
        region_name: us-east-2
        aws_bedrock_bearer_token: br-secret
    - provider_id: vertex
      provider_type: remote::vertexai
      config:
        project: my-proj
        location: us-central1
        access_token: vx-secret
    - provider_id: databricks
      provider_type: remote::databricks
      config:
        base_url: https://adb-123.azuredatabricks.net/serving-endpoints
        databricks_api_token: db-secret
    - provider_id: azure
      provider_type: remote::azure
      config:
        api_base: https://my-res.openai.azure.com/openai/v1
        azure_api_key: az-secret
`

	var cfg gateway.Config
	require.NoError(t, gateway.LoadStackConfigYAML([]byte(yamlCfg), &cfg))

	byID := make(map[string]gateway.ProviderEntry, len(cfg.Providers))
	for _, p := range cfg.Providers {
		byID[p.ProviderID] = p
	}

	expectedURLs := map[string]string{
		"cerebras":     "https://api.cerebras.ai/v1",
		"deepseek":     "https://api.deepseek.com/v1",
		"fireworks":    "https://api.fireworks.ai/inference/v1",
		"groq":         "https://api.groq.com/openai/v1",
		"llama-cpp":    "http://localhost:8080/v1",
		"llama-compat": "https://api.llama.com/compat/v1",
		"meta":         "https://api.meta.ai/v1",
		"mistral":      "https://api.mistral.ai/v1",
		"nvidia":       "https://integrate.api.nvidia.com/v1",
		"ollama":       "http://localhost:11434/v1",
		"sambanova":    "https://api.sambanova.ai/v1",
		"tei":          "http://localhost:8080/v1",
		"together":     "https://api.together.xyz/v1",
		"watsonx":      "https://us-south.ml.cloud.ibm.com",
		"bedrock":      "https://bedrock-runtime.us-east-2.amazonaws.com/openai/v1",
		"vertex":       "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/us-central1/endpoints/openapi",
		"databricks":   "https://adb-123.azuredatabricks.net/serving-endpoints",
		"azure":        "https://my-res.openai.azure.com/openai/v1",
	}
	for id, wantURL := range expectedURLs {
		p, ok := byID[id]
		require.True(t, ok, "missing provider %s", id)
		require.Equal(t, wantURL, p.BaseURL, "provider %s base URL", id)
	}

	require.Equal(t, "gq-secret", byID["groq"].APIKey)
	require.Equal(t, "********", byID["groq"].RawConfig["groq_api_key"])
	require.Equal(t, "br-secret", byID["bedrock"].APIKey)
	require.Equal(t, "vx-secret", byID["vertex"].APIKey)
	require.Equal(t, "db-secret", byID["databricks"].APIKey)
	require.Equal(t, "az-secret", byID["azure"].APIKey)
}

func TestGateway_AzureHeadersAndVertexOpenAPIPath(t *testing.T) {
	t.Parallel()

	var seenAzureAPIKey, seenVertexPath string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Api-Key") != "" {
			seenAzureAPIKey = r.Header.Get("Api-Key")
		}
		if r.URL.Path == "/endpoints/openapi/chat/completions" {
			seenVertexPath = r.URL.Path
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"cmpl-1","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"ok"}}]}`)
	}))
	t.Cleanup(upstream.Close)

	srv := gateway.NewServer(gateway.Config{
		Providers: []gateway.ProviderEntry{
			{
				API:          "inference",
				ProviderID:   "azure",
				ProviderType: "remote::azure",
				BaseURL:      upstream.URL + "/openai/v1",
				APIKey:       "az-live-key",
			},
			{
				API:          "inference",
				ProviderID:   "vertex",
				ProviderType: "remote::vertexai",
				BaseURL:      upstream.URL + "/endpoints/openapi",
				APIKey:       "vx-live-token",
			},
		},
	}, upstream.Client())

	gw := httptest.NewServer(srv.Handler())
	t.Cleanup(gw.Close)

	resp1 := postJSON(t, gw.Client(), gw.URL+"/v1/chat/completions", `{"model":"azure/gpt-4o","messages":[{"role":"user","content":"hi"}]}`)
	_ = resp1.Body.Close()
	require.Equal(t, http.StatusOK, resp1.StatusCode)
	require.Equal(t, "az-live-key", seenAzureAPIKey)

	resp2 := postJSON(t, gw.Client(), gw.URL+"/v1/chat/completions", `{"model":"vertex/gemini-2.5-pro","messages":[{"role":"user","content":"hi"}]}`)
	_ = resp2.Body.Close()
	require.Equal(t, http.StatusOK, resp2.StatusCode)
	require.Equal(t, "/endpoints/openapi/chat/completions", seenVertexPath)
}
