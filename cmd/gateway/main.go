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

package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/ogx-ai/ogx-k8s-operator/pkg/gateway"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "ogx-gateway: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	var (
		configPath             string
		mcpConfigPath          string
		listenAddr             string
		upstreamURL            string
		upstreamType           string
		upstreamID             string
		upstreamAPIKey         string
		apiKey                 string
		tlsCert                string
		tlsKey                 string
		spiffeEnabled          bool
		spiffeSocket           string
		spiffeTrustDomain      string
		spiffeAllowedClients   string
		spiffeAllowedUpstreams string
		spiffeOutboundMTLS     bool
		privacyRedact          bool
	)

	flag.StringVar(&configPath, "config", os.Getenv("OGX_CONFIG"), "Path to OGX config.yaml file")
	flag.StringVar(&mcpConfigPath, "mcp-config", os.Getenv("OGX_MCP_CONFIG"), "Optional path to .mcp.json file with mcpServers entries")
	flag.StringVar(&listenAddr, "listen", envOrDefault("OGX_LISTEN_ADDR", ""), "Listen address (default :8321 or server.port from config)")
	flag.StringVar(&upstreamURL, "upstream-url", os.Getenv("OGX_UPSTREAM_URL"), "Optional direct upstream inference base URL (e.g. http://localhost:11434/v1)")
	flag.StringVar(&upstreamType, "upstream-type", envOrDefault("OGX_UPSTREAM_TYPE", "remote::openai"),
		"Upstream provider type (any OGX remote::* inference type, e.g. remote::openai, remote::anthropic, remote::gemini, remote::groq, remote::ollama, remote::vllm)")
	flag.StringVar(&upstreamID, "upstream-id", envOrDefault("OGX_UPSTREAM_ID", "default"), "Upstream provider ID when using --upstream-url")
	flag.StringVar(&upstreamAPIKey, "upstream-api-key", os.Getenv("OGX_UPSTREAM_API_KEY"), "Upstream API key when using --upstream-url")
	flag.StringVar(&apiKey, "api-key", os.Getenv("OGX_GATEWAY_API_KEY"), "Optional Bearer API key required from callers")
	flag.StringVar(&tlsCert, "tls-cert", os.Getenv("OGX_TLS_CERT"), "Optional TLS certificate file path")
	flag.StringVar(&tlsKey, "tls-key", os.Getenv("OGX_TLS_KEY"), "Optional TLS private key file path")
	flag.BoolVar(&spiffeEnabled, "spiffe-enabled", envBool("OGX_SPIFFE_ENABLED"), "Enable SPIFFE Workload API X.509-SVID mTLS")
	flag.StringVar(&spiffeSocket, "spiffe-socket", os.Getenv("SPIFFE_ENDPOINT_SOCKET"), "SPIFFE Workload API socket address (e.g. unix:///run/spire/sockets/agent.sock)")
	flag.StringVar(&spiffeTrustDomain, "spiffe-trust-domain", os.Getenv("OGX_SPIFFE_TRUST_DOMAIN"), "Optional SPIFFE trust domain to authorize peers against")
	flag.StringVar(&spiffeAllowedClients, "spiffe-allowed-clients", os.Getenv("OGX_SPIFFE_ALLOWED_CLIENTS"), "Optional comma-separated SPIFFE IDs allowed for inbound mTLS")
	flag.StringVar(&spiffeAllowedUpstreams, "spiffe-allowed-upstreams", os.Getenv("OGX_SPIFFE_ALLOWED_UPSTREAMS"), "Optional comma-separated SPIFFE IDs allowed for outbound mTLS")
	flag.BoolVar(&spiffeOutboundMTLS, "spiffe-outbound-mtls", envBool("OGX_SPIFFE_OUTBOUND_MTLS"), "Use SPIFFE X.509-SVID mTLS for outbound provider and MCP requests")
	flag.BoolVar(&privacyRedact, "privacy-redact", envBool("OGX_PRIVACY_REDACT"), "Enable reversible PII/secret redaction before upstream dispatch")
	flag.Parse()

	cfg := gateway.Config{
		ListenAddr:  listenAddr,
		APIKey:      apiKey,
		TLSCertFile: tlsCert,
		TLSKeyFile:  tlsKey,
		SPIFFE: gateway.SPIFFEConfig{
			Enabled:            spiffeEnabled,
			SocketPath:         spiffeSocket,
			TrustDomain:        spiffeTrustDomain,
			AllowedClientIDs:   splitCSV(spiffeAllowedClients),
			AllowedUpstreamIDs: splitCSV(spiffeAllowedUpstreams),
			OutboundMTLS:       spiffeOutboundMTLS,
		},
		PrivacyRedact: privacyRedact,
	}

	if configPath != "" {
		if err := gateway.LoadStackConfigFile(configPath, &cfg); err != nil {
			return fmt.Errorf("failed to load config file: %w", err)
		}
	}
	if mcpConfigPath != "" {
		if err := gateway.LoadMCPServersFile(mcpConfigPath, &cfg); err != nil {
			return fmt.Errorf("failed to load MCP config file: %w", err)
		}
	}
	if upstreamURL == "" && upstreamAPIKey != "" {
		upstreamURL = gateway.DefaultProviderBaseURL(upstreamType)
	}
	if upstreamURL != "" {
		cfg.Providers = append(cfg.Providers, gateway.ProviderEntry{
			API:          "inference",
			ProviderID:   upstreamID,
			ProviderType: upstreamType,
			BaseURL:      strings.TrimRight(upstreamURL, "/"),
			APIKey:       upstreamAPIKey,
			RawConfig:    map[string]interface{}{"base_url": upstreamURL},
		})
	}
	if cfg.ListenAddr == "" {
		cfg.ListenAddr = gateway.DefaultListenAddr
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	srv := gateway.NewServer(cfg, nil)
	return srv.ListenAndServe(ctx)
}

func splitCSV(raw string) []string {
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	parts := strings.Split(raw, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if trimmed := strings.TrimSpace(p); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

func envOrDefault(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func envBool(key string) bool {
	v := strings.ToLower(strings.TrimSpace(os.Getenv(key)))
	return v == "1" || v == "true" || v == "yes"
}
