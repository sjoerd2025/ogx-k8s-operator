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
	"testing"

	"github.com/ogx-ai/ogx-k8s-operator/pkg/gateway"
	"github.com/stretchr/testify/require"
)

func TestGateway_FullSpecRoutes(t *testing.T) {
	t.Parallel()

	gw := httptest.NewServer(gateway.NewServer(gateway.Config{}, nil).Handler())
	t.Cleanup(gw.Close)

	// 1. Inspect & Admin aliases
	for _, path := range []string{"/v1/inspect/routes", "/v1alpha/admin/health", "/v1alpha/admin/version", "/v1alpha/admin/providers", "/v1alpha/admin/connectors"} {
		resp := getURL(t, gw.Client(), gw.URL+path)
		_ = resp.Body.Close()
		require.Equal(t, http.StatusOK, resp.StatusCode, "GET %s", path)
	}

	// 2. Vector-IO insert & query
	insResp := postJSON(t, gw.Client(), gw.URL+"/v1/vector-io/insert", `{"vector_store_id":"vs-io","chunks":[{"chunk_id":"c1","content":"Envoy Gateway and kgateway route traffic"}]}`)
	_ = insResp.Body.Close()
	require.Equal(t, http.StatusNoContent, insResp.StatusCode)

	qResp := postJSON(t, gw.Client(), gw.URL+"/v1/vector-io/query", `{"vector_store_id":"vs-io","query":"kgateway"}`)
	var qOut struct {
		Chunks []map[string]any `json:"chunks"`
		Scores []float64        `json:"scores"`
	}
	require.NoError(t, json.NewDecoder(qResp.Body).Decode(&qOut))
	_ = qResp.Body.Close()
	require.Equal(t, http.StatusOK, qResp.StatusCode)
	require.Len(t, qOut.Chunks, 1)

	// 3. Rerank (/v1alpha/inference/rerank)
	rerankBody := `{"model":"rerank","query":"kubernetes operator","items":["unrelated text","kubernetes operator for OGX"],"top_k":1}`
	rrResp := postJSON(t, gw.Client(), gw.URL+"/v1alpha/inference/rerank", rerankBody)
	var rrOut struct {
		Data []struct {
			Index          int     `json:"index"`
			RelevanceScore float64 `json:"relevance_score"`
		} `json:"data"`
	}
	require.NoError(t, json.NewDecoder(rrResp.Body).Decode(&rrOut))
	_ = rrResp.Body.Close()
	require.Equal(t, http.StatusOK, rrResp.StatusCode)
	require.Len(t, rrOut.Data, 1)
	require.Equal(t, 1, rrOut.Data[0].Index)

	// 4. Batches, Message Batches, Count Tokens, File Processor Jobs
	bResp := postJSON(t, gw.Client(), gw.URL+"/v1/batches", `{"endpoint":"/v1/chat/completions","input_file_id":"file_1"}`)
	var batch gateway.BatchRecord
	require.NoError(t, json.NewDecoder(bResp.Body).Decode(&batch))
	_ = bResp.Body.Close()
	require.Equal(t, http.StatusOK, bResp.StatusCode)
	require.Equal(t, "in_progress", batch.Status)

	cResp := postJSON(t, gw.Client(), gw.URL+"/v1/batches/"+batch.ID+"/cancel", `{}`)
	var cancelled gateway.BatchRecord
	require.NoError(t, json.NewDecoder(cResp.Body).Decode(&cancelled))
	_ = cResp.Body.Close()
	require.Equal(t, "cancelled", cancelled.Status)

	ctResp := postJSON(t, gw.Client(), gw.URL+"/v1/messages/count_tokens", `{"model":"claude","messages":[{"role":"user","content":"Hello world from OGX!"}]}`)
	var ctOut map[string]int
	require.NoError(t, json.NewDecoder(ctResp.Body).Decode(&ctOut))
	_ = ctResp.Body.Close()
	require.Positive(t, ctOut["input_tokens"])

	// 5. Skills + versions + content (/v1alpha/skills)
	skResp := postJSON(t, gw.Client(), gw.URL+"/v1alpha/skills", `{"name":"triage","content":"# Alert Triage Skill"}`)
	var skill gateway.SkillRecord
	require.NoError(t, json.NewDecoder(skResp.Body).Decode(&skill))
	_ = skResp.Body.Close()
	require.Equal(t, http.StatusOK, skResp.StatusCode)
	require.Equal(t, "triage", skill.Name)

	skContent := getURL(t, gw.Client(), gw.URL+"/v1alpha/skills/"+skill.ID+"/content")
	rawContent, err := io.ReadAll(skContent.Body)
	_ = skContent.Body.Close()
	require.NoError(t, err)
	require.Equal(t, "# Alert Triage Skill", string(rawContent))

	vResp := postJSON(t, gw.Client(), gw.URL+"/v1alpha/skills/"+skill.ID+"/versions", `{"version":"v2","content":"# Triage v2"}`)
	_ = vResp.Body.Close()
	require.Equal(t, http.StatusOK, vResp.StatusCode)

	vContent := getURL(t, gw.Client(), gw.URL+"/v1alpha/skills/"+skill.ID+"/versions/v2/content")
	rawV2, err := io.ReadAll(vContent.Body)
	_ = vContent.Body.Close()
	require.NoError(t, err)
	require.Equal(t, "# Triage v2", string(rawV2))
}

func TestGateway_ResponsesRAGStructuredOutputReasoningDiscoveryAndHistory(t *testing.T) {
	t.Parallel()

	var capturedReq map[string]any
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			_, _ = io.WriteString(w, `{"object":"list","data":[{"id":"muse-glimmer","object":"model"}]}`)
			return
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &capturedReq)
		_, _ = io.WriteString(w, `{"id":"chatcmpl-rag","object":"chat.completion","model":"muse-glimmer","choices":[{"message":{"role":"assistant","content":"{\"answer\":\"60\"}"}}]}`)
	}))
	t.Cleanup(upstream.Close)

	yamlCfg := `
version: "2"
providers:
  inference:
    - provider_id: vllm
      provider_type: remote::vllm
      config:
        base_url: ` + upstream.URL + `
connectors:
  - connector_id: k8s-mcp
    connector_type: mcp
    url: http://muster.default.svc:8080/mcp
`
	var cfg gateway.Config
	require.NoError(t, gateway.LoadStackConfigYAML([]byte(yamlCfg), &cfg))

	gw := httptest.NewServer(gateway.NewServer(cfg, upstream.Client()).Handler())
	t.Cleanup(gw.Close)

	// 1. Live upstream model discovery via GET /v1/models
	modelsResp := getURL(t, gw.Client(), gw.URL+"/v1/models")
	var modelsOut struct {
		Data []map[string]any `json:"data"`
	}
	require.NoError(t, json.NewDecoder(modelsResp.Body).Decode(&modelsOut))
	_ = modelsResp.Body.Close()
	require.Len(t, modelsOut.Data, 1)
	require.Equal(t, "muse-glimmer", modelsOut.Data[0]["id"])

	// 2. Connectors loaded from config.yaml visible at /v1alpha/admin/connectors
	connResp := getURL(t, gw.Client(), gw.URL+"/v1alpha/admin/connectors")
	var connOut struct {
		Data []gateway.ConnectorRecord `json:"data"`
	}
	require.NoError(t, json.NewDecoder(connResp.Body).Decode(&connOut))
	_ = connResp.Body.Close()
	require.Len(t, connOut.Data, 1)
	require.Equal(t, "k8s-mcp", connOut.Data[0].ConnectorID)

	// 3. Seed vector store + call POST /v1/responses with file_search + reasoning + structured output
	insResp := postJSON(t, gw.Client(), gw.URL+"/v1/vector-io/insert",
		`{"vector_store_id":"vs-kb","chunks":[{"chunk_id":"doc1","content":"Service retry calculation yields 60 calls"}]}`)
	_ = insResp.Body.Close()
	require.Equal(t, http.StatusNoContent, insResp.StatusCode)

	respBody := `{
		"model": "muse-glimmer",
		"input": "What does the retry calculation yield?",
		"reasoning": {"effort": "high"},
		"text": {"format": {"type": "json_object"}},
		"tools": [{"type": "file_search", "vector_store_ids": ["vs-kb"]}]
	}`
	res := postJSON(t, gw.Client(), gw.URL+"/v1/responses", respBody)
	var stored gateway.StoredResponse
	require.NoError(t, json.NewDecoder(res.Body).Decode(&stored))
	_ = res.Body.Close()
	require.Equal(t, http.StatusOK, res.StatusCode)
	require.Equal(t, "high", capturedReq["reasoning_effort"])
	require.NotNil(t, capturedReq["response_format"])

	rawCaptured, err := json.Marshal(capturedReq)
	require.NoError(t, err)
	require.Contains(t, string(rawCaptured), "Service retry calculation yields 60 calls")

	// 4. GET /v1/responses/{id}/input_items returns saved input
	inResp := getURL(t, gw.Client(), gw.URL+"/v1/responses/"+stored.ID+"/input_items")
	var inOut struct {
		Data []map[string]any `json:"data"`
	}
	require.NoError(t, json.NewDecoder(inResp.Body).Decode(&inOut))
	_ = inResp.Body.Close()
	require.Equal(t, http.StatusOK, inResp.StatusCode)
	require.Len(t, inOut.Data, 1)

	// 5. Chat completion history recorded and queryable via GET /v1/chat/completions/{id} and /messages
	ccResp := postJSON(t, gw.Client(), gw.URL+"/v1/chat/completions",
		`{"model":"muse-glimmer","messages":[{"role":"user","content":"hello"}]}`)
	_ = ccResp.Body.Close()
	require.Equal(t, http.StatusOK, ccResp.StatusCode)

	getCC := getURL(t, gw.Client(), gw.URL+"/v1/chat/completions/chatcmpl-rag")
	_ = getCC.Body.Close()
	require.Equal(t, http.StatusOK, getCC.StatusCode)

	getMsgs := getURL(t, gw.Client(), gw.URL+"/v1/chat/completions/chatcmpl-rag/messages")
	var msgsOut struct {
		Data []map[string]any `json:"data"`
	}
	require.NoError(t, json.NewDecoder(getMsgs.Body).Decode(&msgsOut))
	_ = getMsgs.Body.Close()
	require.Equal(t, http.StatusOK, getMsgs.StatusCode)
	require.Len(t, msgsOut.Data, 1)
}
