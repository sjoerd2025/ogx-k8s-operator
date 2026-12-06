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
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"io"
	"math/big"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ogx-ai/ogx-k8s-operator/pkg/gateway"
	"github.com/spiffe/go-spiffe/v2/bundle/x509bundle"
	"github.com/spiffe/go-spiffe/v2/spiffeid"
	"github.com/spiffe/go-spiffe/v2/spiffetls/tlsconfig"
	"github.com/spiffe/go-spiffe/v2/svid/x509svid"
	"github.com/stretchr/testify/require"
)

type testSPIFFECA struct {
	td     spiffeid.TrustDomain
	caCert *x509.Certificate
	caKey  *ecdsa.PrivateKey
	bundle *x509bundle.Bundle
	serial atomic.Int64
}

func newTestSPIFFECA(t *testing.T, trustDomain string) *testSPIFFECA {
	t.Helper()

	td, err := spiffeid.TrustDomainFromString(trustDomain)
	require.NoError(t, err)

	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)

	now := time.Now()
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "test-spiffe-ca"},
		NotBefore:             now.Add(-time.Hour),
		NotAfter:              now.Add(24 * time.Hour),
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign,
		BasicConstraintsValid: true,
		IsCA:                  true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	require.NoError(t, err)
	cert, err := x509.ParseCertificate(der)
	require.NoError(t, err)

	ca := &testSPIFFECA{
		td:     td,
		caCert: cert,
		caKey:  key,
		bundle: x509bundle.FromX509Authorities(td, []*x509.Certificate{cert}),
	}
	ca.serial.Store(100)
	return ca
}

func (c *testSPIFFECA) issueSVID(t *testing.T, spiffeURI string) *x509svid.SVID {
	t.Helper()

	id, err := spiffeid.FromString(spiffeURI)
	require.NoError(t, err)
	parsedURI, err := url.Parse(spiffeURI)
	require.NoError(t, err)

	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)

	now := time.Now()
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(c.serial.Add(1)),
		Subject:      pkix.Name{CommonName: id.Path()},
		URIs:         []*url.URL{parsedURI},
		NotBefore:    now.Add(-time.Hour),
		NotAfter:     now.Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, c.caCert, &key.PublicKey, c.caKey)
	require.NoError(t, err)
	leaf, err := x509.ParseCertificate(der)
	require.NoError(t, err)

	return &x509svid.SVID{
		ID:           id,
		Certificates: []*x509.Certificate{leaf},
		PrivateKey:   key,
	}
}

type rotatingSPIFFESource struct {
	mu     sync.RWMutex
	svid   *x509svid.SVID
	bundle *x509bundle.Bundle
}

func newRotatingSPIFFESource(svid *x509svid.SVID, bundle *x509bundle.Bundle) *rotatingSPIFFESource {
	return &rotatingSPIFFESource{svid: svid, bundle: bundle}
}

func (s *rotatingSPIFFESource) Rotate(svid *x509svid.SVID) {
	s.mu.Lock()
	s.svid = svid
	s.mu.Unlock()
}

func (s *rotatingSPIFFESource) GetX509SVID() (*x509svid.SVID, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.svid, nil
}

func (s *rotatingSPIFFESource) GetX509BundleForTrustDomain(td spiffeid.TrustDomain) (*x509bundle.Bundle, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return x509bundle.NewSet(s.bundle).GetX509BundleForTrustDomain(td)
}

func (s *rotatingSPIFFESource) Close() error { return nil }

func startMTLSServer(t *testing.T, handler http.Handler, tlsCfg *tls.Config) string {
	t.Helper()

	ln, err := tls.Listen("tcp", "127.0.0.1:0", tlsCfg)
	require.NoError(t, err)
	srv := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
	}
	go func() { _ = srv.Serve(ln) }()
	t.Cleanup(func() {
		_ = srv.Close()
		_ = ln.Close()
	})
	return "https://" + ln.Addr().String()
}

func TestGateway_SPIFFEInboundMTLSAuthAndLiveCertRotation(t *testing.T) {
	t.Parallel()

	ca := newTestSPIFFECA(t, "example.org")
	gwSVID1 := ca.issueSVID(t, "spiffe://example.org/ns/default/sa/ogx-gateway")
	gwSVID2 := ca.issueSVID(t, "spiffe://example.org/ns/default/sa/ogx-gateway")
	allowedClientSVID := ca.issueSVID(t, "spiffe://example.org/ns/default/sa/allowed-agent")
	deniedClientSVID := ca.issueSVID(t, "spiffe://example.org/ns/default/sa/denied-agent")

	gwSource := newRotatingSPIFFESource(gwSVID1, ca.bundle)
	spiffeCfg := gateway.SPIFFEConfig{
		Enabled:          true,
		TrustDomain:      "example.org",
		AllowedClientIDs: []string{"spiffe://example.org/ns/default/sa/allowed-agent"},
		X509Source:       gwSource,
	}

	serverTLS, err := gateway.BuildSPIFFEServerTLSConfig(gwSource, gwSource, spiffeCfg)
	require.NoError(t, err)
	require.Equal(t, uint16(tls.VersionTLS12), serverTLS.MinVersion)

	gwURL := startMTLSServer(t, gateway.NewServer(gateway.Config{SPIFFE: spiffeCfg}, nil).Handler(), serverTLS)

	// 1. Authorized SPIFFE client succeeds and observes initial SVID serial + echoed peer SPIFFE ID
	allowedSrc := newRotatingSPIFFESource(allowedClientSVID, ca.bundle)
	allowedClient, err := gateway.NewSPIFFEHTTPClient(allowedSrc, allowedSrc, gateway.SPIFFEConfig{
		TrustDomain: "example.org",
	}, 0)
	require.NoError(t, err)

	resp1 := getURL(t, allowedClient, gwURL+"/v1/health")
	require.Equal(t, http.StatusOK, resp1.StatusCode)
	require.Equal(t, "spiffe://example.org/ns/default/sa/allowed-agent", resp1.Header.Get("X-Ogx-Client-Spiffe-Id"))
	require.NotNil(t, resp1.TLS)
	require.Equal(t, gwSVID1.Certificates[0].SerialNumber, resp1.TLS.PeerCertificates[0].SerialNumber)
	_ = resp1.Body.Close()

	// 2. Live zero-downtime X.509-SVID rotation on server without restart
	gwSource.Rotate(gwSVID2)
	allowedClient.CloseIdleConnections()

	resp2 := getURL(t, allowedClient, gwURL+"/v1/health")
	require.Equal(t, http.StatusOK, resp2.StatusCode)
	require.NotNil(t, resp2.TLS)
	require.Equal(t, gwSVID2.Certificates[0].SerialNumber, resp2.TLS.PeerCertificates[0].SerialNumber)
	_ = resp2.Body.Close()

	// 3. Unauthorized SPIFFE client ID is rejected during TLS handshake
	deniedSrc := newRotatingSPIFFESource(deniedClientSVID, ca.bundle)
	deniedClient, err := gateway.NewSPIFFEHTTPClient(deniedSrc, deniedSrc, gateway.SPIFFEConfig{
		TrustDomain: "example.org",
	}, 0)
	require.NoError(t, err)

	req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, gwURL+"/v1/health", nil)
	require.NoError(t, err)
	deniedResp, deniedErr := deniedClient.Do(req)
	if deniedResp != nil {
		_ = deniedResp.Body.Close()
	}
	require.Error(t, deniedErr)
}

func TestGateway_SPIFFEOutboundMTLSForUpstreamLLMAndMCP(t *testing.T) {
	t.Parallel()

	ca := newTestSPIFFECA(t, "example.org")
	gwSVID := ca.issueSVID(t, "spiffe://example.org/ns/default/sa/ogx-gateway")
	llmSVID := ca.issueSVID(t, "spiffe://example.org/ns/default/sa/vllm")
	mcpSVID := ca.issueSVID(t, "spiffe://example.org/ns/default/sa/mcp-server")

	gwID := spiffeid.RequireFromString("spiffe://example.org/ns/default/sa/ogx-gateway")

	// mTLS-enforcing mock MCP server that requires gateway's X.509-SVID
	var mcpSeenClientID string
	mcpSrc := newRotatingSPIFFESource(mcpSVID, ca.bundle)
	mcpTLS := tlsconfig.MTLSServerConfig(mcpSrc, mcpSrc, tlsconfig.AuthorizeID(gwID))
	mcpTLS.MinVersion = tls.VersionTLS12
	mcpURL := startMTLSServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mcpSeenClientID = gateway.PeerSPIFFEID(r)
		var rpc struct {
			ID     any    `json:"id"`
			Method string `json:"method"`
		}
		_ = json.NewDecoder(r.Body).Decode(&rpc)
		w.Header().Set("Content-Type", "application/json")
		switch rpc.Method {
		case "initialize":
			w.Header().Set("Mcp-Session-Id", "spiffe-sess-1")
			_, _ = io.WriteString(w, `{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26"}}`)
		case "tools/list":
			_, _ = io.WriteString(w, `{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"spiffe_ping","description":"Ping over mTLS"}]}}`)
		case "tools/call":
			_, _ = io.WriteString(w, `{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"pong-over-mtls"}]}}`)
		}
	}), mcpTLS)

	// mTLS-enforcing mock LLM server that requires gateway's X.509-SVID
	var llmSeenClientID string
	var llmTurns atomic.Int32
	llmSrc := newRotatingSPIFFESource(llmSVID, ca.bundle)
	llmTLS := tlsconfig.MTLSServerConfig(llmSrc, llmSrc, tlsconfig.AuthorizeID(gwID))
	llmTLS.MinVersion = tls.VersionTLS12
	llmURL := startMTLSServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		llmSeenClientID = gateway.PeerSPIFFEID(r)
		w.Header().Set("Content-Type", "application/json")
		if llmTurns.Add(1) == 1 {
			_, _ = io.WriteString(w, `{"id":"c1","object":"chat.completion","choices":[{"message":{"role":"assistant",`+
				`"tool_calls":[{"id":"tc1","type":"function","function":{"name":"spiffe_ping","arguments":"{}"}}]}}]}`)
			return
		}
		_, _ = io.WriteString(w, `{"id":"c2","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"Verified: pong-over-mtls"}}]}`)
	}), llmTLS)

	gwSource := newRotatingSPIFFESource(gwSVID, ca.bundle)
	gwCfg := gateway.Config{
		SPIFFE: gateway.SPIFFEConfig{
			Enabled:      true,
			TrustDomain:  "example.org",
			OutboundMTLS: true,
			X509Source:   gwSource,
		},
		Providers: []gateway.ProviderEntry{
			{
				API:          "inference",
				ProviderID:   "vllm-mtls",
				ProviderType: "remote::vllm",
				BaseURL:      llmURL,
			},
		},
		Connectors: []gateway.ConnectorRecord{
			{
				ConnectorID:   "spiffe-mcp",
				ConnectorType: "mcp",
				URL:           mcpURL,
			},
		},
	}

	gw := httptest.NewServer(gateway.NewServer(gwCfg, nil).Handler())
	t.Cleanup(gw.Close)

	resp := postJSON(t, gw.Client(), gw.URL+"/v1/responses", `{
		"model": "llama-3.3-70b",
		"input": "Ping the mTLS MCP server",
		"tools": [{"type": "mcp", "connector_id": "spiffe-mcp"}]
	}`)
	var stored gateway.StoredResponse
	require.NoError(t, json.NewDecoder(resp.Body).Decode(&stored))
	_ = resp.Body.Close()

	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, "Verified: pong-over-mtls", stored.OutputText)
	require.Equal(t, gwID.String(), llmSeenClientID)
	require.Equal(t, gwID.String(), mcpSeenClientID)
}

func TestGateway_LoadSPIFFEYAMLConfig(t *testing.T) {
	t.Parallel()

	yamlCfg := `
version: "2"
server:
  port: 8443
  spiffe:
    enabled: true
    socket_path: unix:///run/spire/sockets/agent.sock
    trust_domain: example.org
    outbound_mtls: true
    allowed_client_ids:
      - spiffe://example.org/ns/default/sa/agent
    allowed_upstream_ids:
      - spiffe://example.org/ns/default/sa/vllm
`
	var cfg gateway.Config
	require.NoError(t, gateway.LoadStackConfigYAML([]byte(yamlCfg), &cfg))
	require.True(t, cfg.SPIFFE.Active())
	require.Equal(t, "unix:///run/spire/sockets/agent.sock", cfg.SPIFFE.SocketPath)
	require.Equal(t, "example.org", cfg.SPIFFE.TrustDomain)
	require.True(t, cfg.SPIFFE.OutboundMTLS)
	require.Equal(t, []string{"spiffe://example.org/ns/default/sa/agent"}, cfg.SPIFFE.AllowedClientIDs)
	require.Equal(t, []string{"spiffe://example.org/ns/default/sa/vllm"}, cfg.SPIFFE.AllowedUpstreamIDs)
}
