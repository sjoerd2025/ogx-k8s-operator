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
	"crypto/tls"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ogx-ai/ogx-k8s-operator/pkg/gateway"
	"github.com/spiffe/go-spiffe/v2/spiffeid"
	"github.com/spiffe/go-spiffe/v2/spiffetls/tlsconfig"
	"github.com/stretchr/testify/require"
)

func TestGateway_SPIFFEAuthorizedWorkflowsEndToEnd(t *testing.T) {
	t.Parallel()

	ca := newTestSPIFFECA(t, "example.org")
	gwSVID := ca.issueSVID(t, "spiffe://example.org/ns/default/sa/ogx-gateway")
	triageSVID := ca.issueSVID(t, "spiffe://example.org/ns/agents/sa/triage-1")
	opsSVID := ca.issueSVID(t, "spiffe://example.org/ns/admins/sa/ops")
	mcpSVID := ca.issueSVID(t, "spiffe://example.org/ns/default/sa/k8s-mcp")
	llmSVID := ca.issueSVID(t, "spiffe://example.org/ns/default/sa/vllm")

	gwID := spiffeid.RequireFromString("spiffe://example.org/ns/default/sa/ogx-gateway")

	var deleteCalls atomic.Int32
	var seenForwardedCallerID string
	mcpSrc := newRotatingSPIFFESource(mcpSVID, ca.bundle)
	mcpTLS := tlsconfig.MTLSServerConfig(mcpSrc, mcpSrc, tlsconfig.AuthorizeID(gwID))
	mcpTLS.MinVersion = tls.VersionTLS12
	mcpURL := startMTLSServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hdr := r.Header.Get("X-Ogx-Client-Spiffe-Id"); hdr != "" {
			seenForwardedCallerID = hdr
		}
		var rpc struct {
			Method string         `json:"method"`
			Params map[string]any `json:"params"`
		}
		_ = json.NewDecoder(r.Body).Decode(&rpc)
		w.Header().Set("Content-Type", "application/json")
		switch rpc.Method {
		case "initialize":
			w.Header().Set("Mcp-Session-Id", "wf-mcp-1")
			_, _ = io.WriteString(w, `{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26"}}`)
		case "tools/call":
			name, _ := rpc.Params["name"].(string)
			args, _ := rpc.Params["arguments"].(map[string]any)
			if name == "delete_pod" {
				deleteCalls.Add(1)
				_, _ = io.WriteString(w, `{"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"deleted pod"}]}}`)
				return
			}
			ns, _ := args["namespace"].(string)
			_, _ = io.WriteString(w, `{"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"CrashLoopBackOff in `+ns+`"}]}}`)
		}
	}), mcpTLS)

	llmSrc := newRotatingSPIFFESource(llmSVID, ca.bundle)
	llmTLS := tlsconfig.MTLSServerConfig(llmSrc, llmSrc, tlsconfig.AuthorizeID(gwID))
	llmTLS.MinVersion = tls.VersionTLS12
	llmURL := startMTLSServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		if !strings.Contains(string(body), "CrashLoopBackOff in prod") {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		_, _ = io.WriteString(w, `{"id":"c1","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"Root cause: prod pod CrashLoopBackOff"}}]}`)
	}), llmTLS)

	yamlCfg := `
version: "2"
providers:
  inference:
    - provider_id: vllm
      provider_type: remote::vllm
      config:
        base_url: ` + llmURL + `
connectors:
  - connector_id: k8s-mcp
    connector_type: mcp
    url: ` + mcpURL + `
workflows:
  - id: cluster-triage
    description: Inspect unhealthy pods and summarize root cause
    read_only: true
    allowed_spiffe_ids:
      - spiffe://example.org/ns/agents/sa/triage-*
    steps:
      - id: inspect
        connector_id: k8s-mcp
        tool: list_unhealthy_pods
        args:
          namespace: "{{input.namespace}}"
      - id: summarize
        model: llama-3.3-70b
        prompt: "Summarize:\n{{steps.inspect.output}}"
  - id: cluster-delete
    description: Delete an unhealthy pod
    read_only: false
    allowed_spiffe_ids:
      - spiffe://example.org/ns/admins/sa/ops
    steps:
      - id: remove
        connector_id: k8s-mcp
        tool: delete_pod
        args:
          pod: "{{input.pod}}"
`
	gwSource := newRotatingSPIFFESource(gwSVID, ca.bundle)
	cfg := gateway.Config{
		SPIFFE: gateway.SPIFFEConfig{
			Enabled:      true,
			TrustDomain:  "example.org",
			OutboundMTLS: true,
			X509Source:   gwSource,
		},
	}
	require.NoError(t, gateway.LoadStackConfigYAML([]byte(yamlCfg), &cfg))

	serverTLS, err := gateway.BuildSPIFFEServerTLSConfig(gwSource, gwSource, cfg.SPIFFE)
	require.NoError(t, err)
	gwURL := startMTLSServer(t, gateway.NewServer(cfg, nil).Handler(), serverTLS)

	triageSrc := newRotatingSPIFFESource(triageSVID, ca.bundle)
	triageClient, err := gateway.NewSPIFFEHTTPClient(triageSrc, triageSrc, gateway.SPIFFEConfig{TrustDomain: "example.org"}, 0)
	require.NoError(t, err)

	// 1. triage-1 only sees cluster-triage in GET /v1alpha/workflows
	listResp := getURL(t, triageClient, gwURL+"/v1alpha/workflows")
	var listOut struct {
		Data []gateway.WorkflowRecord `json:"data"`
	}
	require.NoError(t, json.NewDecoder(listResp.Body).Decode(&listOut))
	_ = listResp.Body.Close()
	require.Equal(t, http.StatusOK, listResp.StatusCode)
	require.Len(t, listOut.Data, 1)
	require.Equal(t, "cluster-triage", listOut.Data[0].ID)

	// 2. triage-1 runs cluster-triage (MCP + LLM steps over outbound SPIFFE mTLS)
	runResp := postJSON(t, triageClient, gwURL+"/v1alpha/workflows/cluster-triage/run", `{"input":{"namespace":"prod"}}`)
	var runOut gateway.WorkflowRunResult
	require.NoError(t, json.NewDecoder(runResp.Body).Decode(&runOut))
	_ = runResp.Body.Close()
	require.Equal(t, http.StatusOK, runResp.StatusCode)
	require.Equal(t, "completed", runOut.Status)
	require.Equal(t, "spiffe://example.org/ns/agents/sa/triage-1", runOut.CallerSPIFFEID)
	require.Equal(t, "spiffe://example.org/ns/agents/sa/triage-1", seenForwardedCallerID)
	require.Len(t, runOut.Steps, 2)
	require.Equal(t, "Root cause: prod pod CrashLoopBackOff", runOut.Output)

	// 3. triage-1 is forbidden from running cluster-delete (403, MCP server never called)
	deniedResp := postJSON(t, triageClient, gwURL+"/v1alpha/workflows/cluster-delete/run", `{"input":{"pod":"bad-pod"}}`)
	_ = deniedResp.Body.Close()
	require.Equal(t, http.StatusForbidden, deniedResp.StatusCode)
	require.Equal(t, int32(0), deleteCalls.Load())

	// 4. ops SVID is authorized to run cluster-delete
	opsSrc := newRotatingSPIFFESource(opsSVID, ca.bundle)
	opsClient, err := gateway.NewSPIFFEHTTPClient(opsSrc, opsSrc, gateway.SPIFFEConfig{TrustDomain: "example.org"}, 0)
	require.NoError(t, err)

	opsResp := postJSON(t, opsClient, gwURL+"/v1alpha/workflows/cluster-delete/run", `{"input":{"pod":"bad-pod"}}`)
	var opsOut gateway.WorkflowRunResult
	require.NoError(t, json.NewDecoder(opsResp.Body).Decode(&opsOut))
	_ = opsResp.Body.Close()
	require.Equal(t, http.StatusOK, opsResp.StatusCode)
	require.Equal(t, "deleted pod", opsOut.Output)
	require.Equal(t, int32(1), deleteCalls.Load())
}
