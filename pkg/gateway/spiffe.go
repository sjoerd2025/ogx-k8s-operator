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

package gateway

import (
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/spiffe/go-spiffe/v2/bundle/x509bundle"
	"github.com/spiffe/go-spiffe/v2/spiffeid"
	"github.com/spiffe/go-spiffe/v2/spiffetls/tlsconfig"
	"github.com/spiffe/go-spiffe/v2/svid/x509svid"
	"github.com/spiffe/go-spiffe/v2/workloadapi"
)

// SPIFFEX509Source provides live rotating X.509-SVIDs and trust bundles.
// *workloadapi.X509Source satisfies this interface directly.
type SPIFFEX509Source interface {
	x509svid.Source
	x509bundle.Source
	Close() error
}

// SPIFFEConfig configures SPIFFE Workload API X.509-SVID mTLS for inbound
// gateway listeners and outbound provider/MCP requests.
type SPIFFEConfig struct {
	// Enabled activates SPIFFE X.509-SVID mTLS using the Workload API socket
	// (or an injected X509Source).
	Enabled bool
	// SocketPath is the SPIFFE Workload API endpoint address (e.g.
	// unix:///run/spire/sockets/agent.sock). When empty and Enabled is true,
	// go-spiffe reads SPIFFE_ENDPOINT_SOCKET from the environment.
	SocketPath string
	// TrustDomain restricts authorized peers to a specific SPIFFE trust domain
	// (e.g. "example.org") unless explicit Allowed*IDs are specified.
	TrustDomain string
	// AllowedClientIDs restricts inbound mTLS clients to specific SPIFFE IDs.
	AllowedClientIDs []string
	// AllowedUpstreamIDs restricts outbound mTLS upstream/MCP servers to specific SPIFFE IDs.
	AllowedUpstreamIDs []string
	// OutboundMTLS configures the gateway's outbound HTTP client (used for
	// inference providers and MCP connectors) to present the gateway's X.509-SVID
	// and verify upstream X.509-SVIDs via SPIFFE trust bundles.
	OutboundMTLS bool
	// X509Source optionally supplies a pre-initialized SVID/bundle source
	// (primarily for embedding or unit testing without a live SPIRE agent).
	X509Source SPIFFEX509Source
}

// Active reports whether SPIFFE X.509-SVID mTLS is configured.
func (c SPIFFEConfig) Active() bool {
	return c.Enabled || c.SocketPath != "" || c.X509Source != nil
}

// NewWorkloadAPIX509Source connects to the SPIFFE Workload API and waits for
// the initial X.509-SVID and trust bundle update.
func NewWorkloadAPIX509Source(ctx context.Context, socketPath string) (*workloadapi.X509Source, error) {
	var opts []workloadapi.X509SourceOption
	if addr := strings.TrimSpace(socketPath); addr != "" {
		opts = append(opts, workloadapi.WithClientOptions(workloadapi.WithAddr(addr)))
	}
	source, err := workloadapi.NewX509Source(ctx, opts...)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize SPIFFE Workload API X509Source: %w", err)
	}
	return source, nil
}

// BuildSPIFFEServerTLSConfig builds a TLS 1.2+ mTLS server *tls.Config backed by
// live rotating X.509-SVIDs and trust bundles.
func BuildSPIFFEServerTLSConfig(svidSrc x509svid.Source, bundleSrc x509bundle.Source, cfg SPIFFEConfig) (*tls.Config, error) {
	authorizer, err := buildSPIFFEAuthorizer(cfg.AllowedClientIDs, cfg.TrustDomain)
	if err != nil {
		return nil, fmt.Errorf("failed to build SPIFFE server authorizer: %w", err)
	}
	tlsCfg := tlsconfig.MTLSServerConfig(svidSrc, bundleSrc, authorizer)
	tlsCfg.MinVersion = tls.VersionTLS12
	return tlsCfg, nil
}

// BuildSPIFFEClientTLSConfig builds a TLS 1.2+ mTLS client *tls.Config backed by
// live rotating X.509-SVIDs and trust bundles for outbound provider/MCP calls.
func BuildSPIFFEClientTLSConfig(svidSrc x509svid.Source, bundleSrc x509bundle.Source, cfg SPIFFEConfig) (*tls.Config, error) {
	authorizer, err := buildSPIFFEAuthorizer(cfg.AllowedUpstreamIDs, cfg.TrustDomain)
	if err != nil {
		return nil, fmt.Errorf("failed to build SPIFFE client authorizer: %w", err)
	}
	tlsCfg := tlsconfig.MTLSClientConfig(svidSrc, bundleSrc, authorizer)
	tlsCfg.MinVersion = tls.VersionTLS12
	return tlsCfg, nil
}

// NewSPIFFEHTTPClient constructs an *http.Client configured with SPIFFE X.509-SVID
// outbound mTLS (TLS 1.2+) and automatic SVID/bundle rotation.
func NewSPIFFEHTTPClient(svidSrc x509svid.Source, bundleSrc x509bundle.Source, cfg SPIFFEConfig, timeout time.Duration) (*http.Client, error) {
	tlsCfg, err := BuildSPIFFEClientTLSConfig(svidSrc, bundleSrc, cfg)
	if err != nil {
		return nil, err
	}
	baseTransport, ok := http.DefaultTransport.(*http.Transport)
	if !ok {
		return nil, errors.New("failed to clone default HTTP transport: unexpected transport type")
	}
	transport := baseTransport.Clone()
	transport.TLSClientConfig = tlsCfg
	if timeout <= 0 {
		timeout = DefaultUpstreamTimeout
	}
	return &http.Client{
		Timeout:   timeout,
		Transport: transport,
	}, nil
}

// PeerSPIFFEID extracts the authenticated SPIFFE ID from an inbound mTLS HTTP request.
// Returns an empty string if the connection did not present a valid X.509-SVID.
func PeerSPIFFEID(r *http.Request) string {
	if r == nil || r.TLS == nil || len(r.TLS.PeerCertificates) == 0 {
		return ""
	}
	id, err := x509svid.IDFromCert(r.TLS.PeerCertificates[0])
	if err != nil {
		return ""
	}
	return id.String()
}

func buildSPIFFEAuthorizer(allowedIDs []string, trustDomain string) (tlsconfig.Authorizer, error) {
	ids, err := parseSPIFFEIDList(allowedIDs)
	if err != nil {
		return nil, err
	}
	if len(ids) > 0 {
		return tlsconfig.AuthorizeOneOf(ids...), nil
	}
	if td := strings.TrimSpace(trustDomain); td != "" {
		parsedTD, tdErr := spiffeid.TrustDomainFromString(td)
		if tdErr != nil {
			return nil, fmt.Errorf("failed to parse SPIFFE trust domain %q: %w", td, tdErr)
		}
		return tlsconfig.AuthorizeMemberOf(parsedTD), nil
	}
	return tlsconfig.AuthorizeAny(), nil
}

func parseSPIFFEIDList(raw []string) ([]spiffeid.ID, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	ids := make([]spiffeid.ID, 0, len(raw))
	for _, entry := range raw {
		trimmed := strings.TrimSpace(entry)
		if trimmed == "" {
			continue
		}
		id, err := spiffeid.FromString(trimmed)
		if err != nil {
			return nil, fmt.Errorf("failed to parse SPIFFE ID %q: %w", trimmed, err)
		}
		ids = append(ids, id)
	}
	return ids, nil
}

func applyRawSPIFFEConfig(server map[string]interface{}, cfg *Config) {
	raw, ok := server["spiffe"].(map[string]interface{})
	if !ok {
		return
	}
	cfg.SPIFFE.Enabled = cfg.SPIFFE.Enabled || boolFromMap(raw, "enabled")
	cfg.SPIFFE.SocketPath = firstNonEmpty(cfg.SPIFFE.SocketPath, stringFromMap(raw, "socket_path"))
	cfg.SPIFFE.TrustDomain = firstNonEmpty(cfg.SPIFFE.TrustDomain, stringFromMap(raw, "trust_domain"))
	if len(cfg.SPIFFE.AllowedClientIDs) == 0 {
		cfg.SPIFFE.AllowedClientIDs = stringSliceFromMap(raw, "allowed_client_ids")
	}
	if len(cfg.SPIFFE.AllowedUpstreamIDs) == 0 {
		cfg.SPIFFE.AllowedUpstreamIDs = stringSliceFromMap(raw, "allowed_upstream_ids")
	}
	cfg.SPIFFE.OutboundMTLS = cfg.SPIFFE.OutboundMTLS || boolFromMap(raw, "outbound_mtls")
}

func boolFromMap(m map[string]interface{}, key string) bool {
	v, ok := m[key].(bool)
	return ok && v
}

func stringSliceFromMap(m map[string]interface{}, key string) []string {
	raw, ok := m[key].([]interface{})
	if !ok || len(raw) == 0 {
		return nil
	}
	out := make([]string, 0, len(raw))
	for _, item := range raw {
		if s, isStr := item.(string); isStr && strings.TrimSpace(s) != "" {
			out = append(out, strings.TrimSpace(s))
		}
	}
	return out
}
