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
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	ogxiov1beta1 "github.com/ogx-ai/ogx-k8s-operator/api/v1beta1"
	operatorconfig "github.com/ogx-ai/ogx-k8s-operator/pkg/config"
	"github.com/ogx-ai/ogx-k8s-operator/pkg/gateway"
	"github.com/stretchr/testify/require"
)

func newMockArcadeMCPServer(t *testing.T, expectedToken string, useSSE bool) *httptest.Server {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+expectedToken {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = io.WriteString(w, `{"name":"invalid_authorization","message":"Missing or invalid Authorization header"}`)
			return
		}

		var rpc struct {
			ID     any            `json:"id"`
			Method string         `json:"method"`
			Params map[string]any `json:"params"`
		}
		if err := json.NewDecoder(r.Body).Decode(&rpc); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}

		var respPayload map[string]any
		switch rpc.Method {
		case "initialize":
			w.Header().Set("Mcp-Session-Id", "sess-arcade-1")
			respPayload = map[string]any{
				"jsonrpc": "2.0",
				"id":      rpc.ID,
				"result":  map[string]any{"protocolVersion": "2025-03-26"},
			}
		case "tools/list":
			respPayload = map[string]any{
				"jsonrpc": "2.0",
				"id":      rpc.ID,
				"result": map[string]any{
					"tools": []map[string]any{
						{
							"name":        "arcade_get_weather",
							"description": "Get weather for a city",
							"inputSchema": map[string]any{
								"type": "object",
								"properties": map[string]any{
									"city": map[string]any{"type": "string"},
								},
							},
						},
					},
				},
			}
		case "tools/call":
			args, _ := rpc.Params["arguments"].(map[string]any)
			city, _ := args["city"].(string)
			respPayload = map[string]any{
				"jsonrpc": "2.0",
				"id":      rpc.ID,
				"result": map[string]any{
					"content": []map[string]any{
						{"type": "text", "text": "Sunny 22C in " + city},
					},
				},
			}
		}

		encoded, _ := json.Marshal(respPayload)
		if useSSE {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, "event: message\ndata: "+string(encoded)+"\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(encoded)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestGateway_MCPConnectorDiscoveryAndResponsesToolLoop(t *testing.T) {
	t.Parallel()

	mcpSrv := newMockArcadeMCPServer(t, "arcade-secret-token", true)

	// Mock LLM: turn 1 requests arcade_get_weather tool call; turn 2 synthesizes final answer.
	var llmTurns atomic.Int32
	llmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		turn := llmTurns.Add(1)
		w.Header().Set("Content-Type", "application/json")
		if turn == 1 {
			_, _ = io.WriteString(w, `{
				"id": "cmpl-1",
				"object": "chat.completion",
				"model": "llama-3.3-70b",
				"choices": [{
					"message": {
						"role": "assistant",
						"content": null,
						"tool_calls": [{
							"id": "call_1",
							"type": "function",
							"function": {
								"name": "arcade_get_weather",
								"arguments": "{\"city\":\"Amsterdam\"}"
							}
						}]
					},
					"finish_reason": "tool_calls"
				}]
			}`)
			return
		}

		body, _ := io.ReadAll(r.Body)
		if !containsAll(string(body), "Sunny 22C in Amsterdam", "call_1") {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		_, _ = io.WriteString(w, `{
			"id": "cmpl-2",
			"object": "chat.completion",
			"model": "llama-3.3-70b",
			"choices": [{
				"message": {
					"role": "assistant",
					"content": "It is currently Sunny 22C in Amsterdam."
				},
				"finish_reason": "stop"
			}]
		}`)
	}))
	t.Cleanup(llmSrv.Close)

	yamlCfg := `
version: "2"
providers:
  inference:
    - provider_id: vllm
      provider_type: remote::vllm
      config:
        base_url: ` + llmSrv.URL + `
connectors:
  - connector_id: arcade
    connector_type: mcp
    url: ` + mcpSrv.URL + `
    authorization: arcade-secret-token
`
	var cfg gateway.Config
	require.NoError(t, gateway.LoadStackConfigYAML([]byte(yamlCfg), &cfg))

	gw := httptest.NewServer(gateway.NewServer(cfg, llmSrv.Client()).Handler())
	t.Cleanup(gw.Close)

	// 0. Ensure connector listing does not leak authorization secret
	connResp := getURL(t, gw.Client(), gw.URL+"/v1alpha/admin/connectors")
	connBytes, err := io.ReadAll(connResp.Body)
	_ = connResp.Body.Close()
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, connResp.StatusCode)
	require.NotContains(t, string(connBytes), "arcade-secret-token")

	// 1. Live tool discovery via GET /v1alpha/admin/connectors/arcade/tools (over SSE MCP)
	toolsResp := getURL(t, gw.Client(), gw.URL+"/v1alpha/admin/connectors/arcade/tools")
	var toolsOut struct {
		Data []map[string]any `json:"data"`
	}
	require.NoError(t, json.NewDecoder(toolsResp.Body).Decode(&toolsOut))
	_ = toolsResp.Body.Close()
	require.Equal(t, http.StatusOK, toolsResp.StatusCode)
	require.Len(t, toolsOut.Data, 1)
	require.Equal(t, "arcade_get_weather", toolsOut.Data[0]["name"])

	// 1b. Single tool lookup via GET /v1alpha/admin/connectors/arcade/tools/arcade_get_weather
	toolResp := getURL(t, gw.Client(), gw.URL+"/v1alpha/admin/connectors/arcade/tools/arcade_get_weather")
	var toolOut map[string]any
	require.NoError(t, json.NewDecoder(toolResp.Body).Decode(&toolOut))
	_ = toolResp.Body.Close()
	require.Equal(t, http.StatusOK, toolResp.StatusCode)
	require.Equal(t, "arcade_get_weather", toolOut["name"])

	// 2. Direct tool invocation via POST /v1/tool-runtime/invoke
	invResp := postJSON(t, gw.Client(), gw.URL+"/v1/tool-runtime/invoke",
		`{"connector_id":"arcade","tool_name":"arcade_get_weather","kwargs":{"city":"Rotterdam"}}`)
	var invOut map[string]string
	require.NoError(t, json.NewDecoder(invResp.Body).Decode(&invOut))
	_ = invResp.Body.Close()
	require.Equal(t, http.StatusOK, invResp.StatusCode)
	require.Equal(t, "Sunny 22C in Rotterdam", invOut["content"])

	// 2b. Direct tool invocation against a JSON-mode MCP server via explicit server_url & authorization
	jsonMCPSrv := newMockArcadeMCPServer(t, "direct-json-token", false)
	directResp := postJSON(t, gw.Client(), gw.URL+"/v1/tool-runtime/invoke",
		`{"server_url":"`+jsonMCPSrv.URL+`","authorization":"direct-json-token","tool_name":"arcade_get_weather","kwargs":{"city":"Utrecht"}}`)
	var directOut map[string]string
	require.NoError(t, json.NewDecoder(directResp.Body).Decode(&directOut))
	_ = directResp.Body.Close()
	require.Equal(t, http.StatusOK, directResp.StatusCode)
	require.Equal(t, "Sunny 22C in Utrecht", directOut["content"])

	// 3. Full multi-turn POST /v1/responses MCP tool-calling loop (referencing connector_id: "arcade")
	resp := postJSON(t, gw.Client(), gw.URL+"/v1/responses", `{
		"model": "llama-3.3-70b",
		"input": "What is the weather in Amsterdam?",
		"tools": [{"type": "mcp", "connector_id": "arcade"}]
	}`)
	var stored gateway.StoredResponse
	require.NoError(t, json.NewDecoder(resp.Body).Decode(&stored))
	_ = resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, int32(2), llmTurns.Load())
	require.Equal(t, "It is currently Sunny 22C in Amsterdam.", stored.OutputText)
}

func TestGateway_OperatorGeneratedConfigWithMCPConnector(t *testing.T) {
	mcpSrv := newMockArcadeMCPServer(t, "operator-injected-token", true)

	spec := &ogxiov1beta1.OGXServerSpec{
		Distribution: ogxiov1beta1.DistributionSpec{Name: "starter"},
		Connectors: []ogxiov1beta1.ConnectorSpec{
			{
				ConnectorID:   "arcade",
				ConnectorType: "mcp",
				URL:           mcpSrv.URL,
				Authorization: &ogxiov1beta1.SecretKeyRef{Name: "arcade-secret", Key: "token"},
			},
		},
	}

	generated, err := operatorconfig.GenerateConfig(spec, []byte("version: '2'\napis: [inference]\n"), false)
	require.NoError(t, err)
	require.Len(t, generated.EnvVars, 1)

	// Simulate Kubernetes injecting the Secret env var into the ogx-gateway container.
	t.Setenv(generated.EnvVars[0].Name, "operator-injected-token")

	var cfg gateway.Config
	require.NoError(t, gateway.LoadStackConfigYAML([]byte(generated.ConfigYAML), &cfg))

	gw := httptest.NewServer(gateway.NewServer(cfg, mcpSrv.Client()).Handler())
	t.Cleanup(gw.Close)

	toolsResp := getURL(t, gw.Client(), gw.URL+"/v1alpha/admin/connectors/arcade/tools")
	var toolsOut struct {
		Data []map[string]any `json:"data"`
	}
	require.NoError(t, json.NewDecoder(toolsResp.Body).Decode(&toolsOut))
	_ = toolsResp.Body.Close()
	require.Equal(t, http.StatusOK, toolsResp.StatusCode)
	require.Len(t, toolsOut.Data, 1)
	require.Equal(t, "arcade_get_weather", toolsOut.Data[0]["name"])
}

func TestGateway_LoadMCPServersJSON(t *testing.T) {
	t.Setenv("CODEGENOME_TOKEN", "cg-secret-token")

	rawJSON := `{
		"mcpServers": {
			"codegenome": {
				"type": "http",
				"url": "https://api.codegenomeproject.org/mcp",
				"headers": {
					"Authorization": "Bearer ${env.CODEGENOME_TOKEN}",
					"X-Custom": "ogx"
				}
			}
		}
	}`

	var cfg gateway.Config
	require.NoError(t, gateway.LoadMCPServersJSON([]byte(rawJSON), &cfg))
	require.Len(t, cfg.Connectors, 1)
	require.Equal(t, "codegenome", cfg.Connectors[0].ConnectorID)
	require.Equal(t, "mcp", cfg.Connectors[0].ConnectorType)
	require.Equal(t, "https://api.codegenomeproject.org/mcp", cfg.Connectors[0].URL)
	require.Equal(t, "Bearer cg-secret-token", cfg.Connectors[0].Authorization)
	require.Equal(t, "ogx", cfg.Connectors[0].Headers["X-Custom"])
}

func containsAll(haystack string, needles ...string) bool {
	for _, n := range needles {
		if !strings.Contains(haystack, n) {
			return false
		}
	}
	return true
}
