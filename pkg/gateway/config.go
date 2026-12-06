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
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

const (
	// DefaultListenAddr is the standard OGX API server listen address.
	DefaultListenAddr = ":8321"
	// DefaultVersion is reported by GET /v1/version when no version override is provided.
	DefaultVersion = "0.5.0-gateway"
	// DefaultUpstreamTimeout is the default timeout for upstream provider calls.
	DefaultUpstreamTimeout = 60 * time.Second
	// DefaultCircuitCooldown is the cooldown period after tripping a provider circuit breaker.
	DefaultCircuitCooldown = 30 * time.Second
	// DefaultTripThreshold is the consecutive failure count before tripping a provider circuit.
	DefaultTripThreshold  = 3
	providerTypeAnthropic = "remote::anthropic"
	providerTypeAzure     = "remote::azure"
	providerTypeBedrock   = "remote::bedrock"
	providerTypeVertexAI  = "remote::vertexai"
)

// defaultInferenceBaseURLs maps upstream ogx-ai/ogx remote inference provider
// types (hyphen-normalized) to their default OpenAI-compatible or native API
// base URLs. Providers that require a cluster/tenant-specific endpoint (such as
// remote::vllm, remote::sglang, remote::azure, remote::databricks, remote::runpod,
// remote::oci, remote::typesafe) supply base_url/url in config.
var defaultInferenceBaseURLs = map[string]string{
	"remote::anthropic":                 "https://api.anthropic.com",
	"remote::cerebras":                  "https://api.cerebras.ai/v1",
	"remote::deepseek":                  "https://api.deepseek.com/v1",
	"remote::fireworks":                 "https://api.fireworks.ai/inference/v1",
	"remote::gemini":                    "https://generativelanguage.googleapis.com/v1beta/openai",
	"remote::groq":                      "https://api.groq.com/openai/v1",
	"remote::llama-cpp-server":          "http://localhost:8080/v1",
	"remote::llama-openai-compat":       "https://api.llama.com/compat/v1",
	"remote::meta":                      "https://api.meta.ai/v1",
	"remote::mistral":                   "https://api.mistral.ai/v1",
	"remote::nvidia":                    "https://integrate.api.nvidia.com/v1",
	"remote::ollama":                    "http://localhost:11434/v1",
	"remote::openai":                    "https://api.openai.com/v1",
	"remote::sambanova":                 "https://api.sambanova.ai/v1",
	"remote::text-embeddings-inference": "http://localhost:8080/v1",
	"remote::together":                  "https://api.together.xyz/v1",
	"remote::watsonx":                   "https://us-south.ml.cloud.ibm.com",
}

// providerAPIKeyFields lists all credential field names recognized across
// upstream ogx-ai/ogx remote inference provider configs.
var providerAPIKeyFields = []string{
	"api_key",
	"api_token",
	"access_token",
	"openai_api_key",
	"anthropic_api_key",
	"gemini_api_key",
	"azure_api_key",
	"cerebras_api_key",
	"databricks_api_token",
	"deepseek_api_key",
	"fireworks_api_key",
	"groq_api_key",
	"llama_api_key",
	"meta_api_key",
	"mistral_api_key",
	"nvidia_api_key",
	"runpod_api_token",
	"sambanova_api_key",
	"together_api_key",
	"watsonx_api_key",
	"aws_bedrock_bearer_token",
	"aws_bearer_token_bedrock",
}

// DefaultProviderBaseURL returns the default upstream base URL for a known
// ogx-ai/ogx remote inference provider type (accepting both hyphen and
// underscore variants), or empty string if the provider requires an explicit URL.
func DefaultProviderBaseURL(providerType string) string {
	normalized := strings.ReplaceAll(strings.ToLower(strings.TrimSpace(providerType)), "_", "-")
	return defaultInferenceBaseURLs[normalized]
}

var envExprRegex = regexp.MustCompile(`\$\{env\.([A-Za-z_][A-Za-z0-9_]*)(?::=([^}]*))?\}`)

// Config defines runtime settings for the OGX API Gateway Server.
type Config struct {
	ListenAddr      string
	Version         string
	APIKey          string
	TLSCertFile     string
	TLSKeyFile      string
	SPIFFE          SPIFFEConfig
	PrivacyRedact   bool
	UpstreamTimeout time.Duration
	CircuitCooldown time.Duration
	TripThreshold   int
	Providers       []ProviderEntry
	Models          []ModelEntry
	Connectors      []ConnectorRecord
	Workflows       []WorkflowRecord
}

// ProviderEntry describes a configured backend provider.
type ProviderEntry struct {
	API          string                 `json:"api"                yaml:"api"`
	ProviderID   string                 `json:"provider_id"        yaml:"provider_id"`
	ProviderType string                 `json:"provider_type"      yaml:"provider_type"`
	BaseURL      string                 `json:"base_url,omitempty" yaml:"base_url,omitempty"`
	APIKey       string                 `json:"-"                  yaml:"-"`
	Headers      map[string]string      `json:"-"                  yaml:"-"`
	RawConfig    map[string]interface{} `json:"config"             yaml:"config"`
}

// ModelEntry describes a registered model mapped to a provider.
type ModelEntry struct {
	ID            string `json:"id"`
	ProviderID    string `json:"provider_id"`
	ModelType     string `json:"model_type,omitempty"`
	ContextLength int    `json:"context_length,omitempty"`
}

// rawStackConfig mirrors the OGX config.yaml format emitted by pkg/config.
type rawStackConfig struct {
	Version             string                        `yaml:"version"`
	Providers           map[string][]rawStackProvider `yaml:"providers"`
	RegisteredResources *rawRegisteredResources       `yaml:"registered_resources"`
	Connectors          []rawConnector                `yaml:"connectors"`
	MCPServers          map[string]rawMCPServer       `yaml:"mcpServers"`
	Workflows           []WorkflowRecord              `yaml:"workflows"`
	Server              map[string]interface{}        `yaml:"server"`
}

type rawMCPServer struct {
	Type          string            `json:"type"          yaml:"type"`
	URL           string            `json:"url"           yaml:"url"`
	Authorization string            `json:"authorization" yaml:"authorization"`
	Headers       map[string]string `json:"headers"       yaml:"headers"`
}

type rawConnector struct {
	ConnectorID   string            `yaml:"connector_id"`
	ConnectorType string            `yaml:"connector_type"`
	URL           string            `yaml:"url"`
	Authorization string            `yaml:"authorization"`
	Headers       map[string]string `yaml:"headers"`
}

type rawStackProvider struct {
	ProviderID   string                 `yaml:"provider_id"`
	ProviderType string                 `yaml:"provider_type"`
	Config       map[string]interface{} `yaml:"config"`
}

type rawRegisteredResources struct {
	Models []rawRegisteredModel `yaml:"models"`
}

type rawRegisteredModel struct {
	ModelID       string `yaml:"model_id"`
	ProviderID    string `yaml:"provider_id"`
	ModelType     string `yaml:"model_type"`
	ContextLength int    `yaml:"context_length"`
}

// LoadStackConfigFile parses an OGX config.yaml file and populates providers,
// models, and server listen address into Config.
func LoadStackConfigFile(path string, cfg *Config) error {
	cleanPath := filepath.Clean(path)
	data, err := os.ReadFile(cleanPath)
	if err != nil {
		return fmt.Errorf("failed to read gateway config %q: %w", cleanPath, err)
	}
	return LoadStackConfigYAML(data, cfg)
}

// LoadStackConfigYAML parses raw OGX config.yaml bytes with ${env.VAR:=default} expansion.
func LoadStackConfigYAML(data []byte, cfg *Config) error {
	expanded := expandEnvExpressions(string(data), os.LookupEnv)

	var raw rawStackConfig
	if err := yaml.Unmarshal([]byte(expanded), &raw); err != nil {
		return fmt.Errorf("failed to parse gateway config YAML: %w", err)
	}

	applyRawServerConfig(raw.Server, cfg)
	cfg.Providers = append(cfg.Providers, extractProviders(raw.Providers)...)
	if raw.RegisteredResources != nil {
		for _, m := range raw.RegisteredResources.Models {
			if m.ModelID == "" {
				continue
			}
			cfg.Models = append(cfg.Models, ModelEntry{
				ID:            m.ModelID,
				ProviderID:    m.ProviderID,
				ModelType:     m.ModelType,
				ContextLength: m.ContextLength,
			})
		}
	}
	for _, c := range raw.Connectors {
		if c.ConnectorID == "" {
			continue
		}
		cfg.Connectors = append(cfg.Connectors, ConnectorRecord{
			ConnectorID:   c.ConnectorID,
			ConnectorType: c.ConnectorType,
			URL:           c.URL,
			Authorization: c.Authorization,
			Headers:       c.Headers,
		})
	}
	appendMCPServersAsConnectors(raw.MCPServers, cfg)
	for _, wf := range raw.Workflows {
		if wf.ID != "" {
			cfg.Workflows = append(cfg.Workflows, wf)
		}
	}
	return nil
}

// LoadMCPServersFile loads standard .mcp.json format ({"mcpServers": {...}})
// into Config.Connectors with ${env.VAR:=default} expansion.
func LoadMCPServersFile(path string, cfg *Config) error {
	cleanPath := filepath.Clean(path)
	data, err := os.ReadFile(cleanPath)
	if err != nil {
		return fmt.Errorf("failed to read MCP config %q: %w", cleanPath, err)
	}
	return LoadMCPServersJSON(data, cfg)
}

// LoadMCPServersJSON parses standard .mcp.json bytes ({"mcpServers": {...}})
// and appends HTTP/MCP entries to Config.Connectors.
func LoadMCPServersJSON(data []byte, cfg *Config) error {
	expanded := expandEnvExpressions(string(data), os.LookupEnv)
	var doc struct {
		MCPServers map[string]rawMCPServer `json:"mcpServers"`
	}
	if err := json.Unmarshal([]byte(expanded), &doc); err != nil {
		return fmt.Errorf("failed to parse MCP config JSON: %w", err)
	}
	appendMCPServersAsConnectors(doc.MCPServers, cfg)
	return nil
}

func appendMCPServersAsConnectors(servers map[string]rawMCPServer, cfg *Config) {
	for name, srv := range servers {
		if name == "" || strings.TrimSpace(srv.URL) == "" {
			continue
		}
		auth := srv.Authorization
		headers := make(map[string]string, len(srv.Headers))
		for k, v := range srv.Headers {
			if strings.EqualFold(k, "Authorization") && auth == "" {
				auth = v
				continue
			}
			headers[k] = v
		}
		cfg.Connectors = append(cfg.Connectors, ConnectorRecord{
			ConnectorID:   name,
			ConnectorType: "mcp",
			URL:           strings.TrimSpace(srv.URL),
			Authorization: auth,
			Headers:       headers,
		})
	}
}

func applyRawServerConfig(server map[string]interface{}, cfg *Config) {
	if server == nil {
		return
	}
	applyRawSPIFFEConfig(server, cfg)
	if cfg.ListenAddr != "" {
		return
	}
	host := stringFromMap(server, "host")
	port := intFromMap(server, "port")
	if port > 0 {
		cfg.ListenAddr = fmt.Sprintf("%s:%d", host, port)
	}
}

func extractProviders(raw map[string][]rawStackProvider) []ProviderEntry {
	total := 0
	for _, list := range raw {
		total += len(list)
	}
	out := make([]ProviderEntry, 0, total)
	for apiName, list := range raw {
		for _, p := range list {
			out = append(out, buildProviderEntry(apiName, p))
		}
	}
	return out
}

func buildProviderEntry(apiName string, p rawStackProvider) ProviderEntry {
	entry := ProviderEntry{
		API:          apiName,
		ProviderID:   p.ProviderID,
		ProviderType: p.ProviderType,
		RawConfig:    sanitizeProviderConfig(p.Config),
	}
	entry.BaseURL = resolveProviderBaseURL(p.ProviderType, p.Config)
	entry.APIKey = extractProviderAPIKey(p.Config)
	entry.Headers = extractProviderHeaders(p.Config)
	return entry
}

func extractProviderAPIKey(cfg map[string]interface{}) string {
	for _, field := range providerAPIKeyFields {
		if v := stringFromMap(cfg, field); v != "" {
			return v
		}
	}
	return ""
}

func resolveProviderBaseURL(providerType string, cfg map[string]interface{}) string {
	if u := firstNonEmpty(
		stringFromMap(cfg, "base_url"),
		stringFromMap(cfg, "url"),
		stringFromMap(cfg, "api_base"),
	); u != "" {
		return strings.TrimRight(u, "/")
	}
	if u := DefaultProviderBaseURL(providerType); u != "" {
		return u
	}
	return resolveCloudProviderBaseURL(providerType, cfg)
}

func resolveCloudProviderBaseURL(providerType string, cfg map[string]interface{}) string {
	switch strings.ToLower(strings.TrimSpace(providerType)) {
	case providerTypeBedrock:
		if region := firstNonEmpty(stringFromMap(cfg, "region_name"), stringFromMap(cfg, "region")); region != "" {
			return fmt.Sprintf("https://bedrock-runtime.%s.amazonaws.com/openai/v1", region)
		}
	case providerTypeVertexAI:
		project := stringFromMap(cfg, "project")
		location := stringFromMap(cfg, "location")
		if project != "" && location != "" {
			return fmt.Sprintf("https://%s-aiplatform.googleapis.com/v1beta1/projects/%s/locations/%s/endpoints/openapi", location, project, location)
		}
	}
	return ""
}

func extractProviderHeaders(cfg map[string]interface{}) map[string]string {
	netMap, ok := cfg["network"].(map[string]interface{})
	if !ok {
		return nil
	}
	rawHeaders, ok := netMap["headers"].(map[string]interface{})
	if !ok || len(rawHeaders) == 0 {
		return nil
	}
	headers := make(map[string]string, len(rawHeaders))
	for k, v := range rawHeaders {
		if s, isStr := v.(string); isStr {
			headers[k] = s
		}
	}
	return headers
}

func sanitizeProviderConfig(cfg map[string]interface{}) map[string]interface{} {
	if cfg == nil {
		return map[string]interface{}{}
	}
	out := make(map[string]interface{}, len(cfg))
	for k, v := range cfg {
		lower := strings.ToLower(k)
		if strings.Contains(lower, "key") || strings.Contains(lower, "token") || strings.Contains(lower, "secret") || strings.Contains(lower, "password") {
			out[k] = "********"
			continue
		}
		out[k] = v
	}
	return out
}

func expandEnvExpressions(input string, lookup func(string) (string, bool)) string {
	return envExprRegex.ReplaceAllStringFunc(input, func(match string) string {
		sub := envExprRegex.FindStringSubmatch(match)
		if len(sub) < 2 {
			return match
		}
		if val, ok := lookup(sub[1]); ok && val != "" {
			return val
		}
		if len(sub) >= 3 && sub[2] != "" {
			return sub[2]
		}
		return ""
	})
}

func stringFromMap(m map[string]interface{}, key string) string {
	if m == nil {
		return ""
	}
	s, _ := m[key].(string)
	return strings.TrimSpace(s)
}

func intFromMap(m map[string]interface{}, key string) int {
	if m == nil {
		return 0
	}
	switch v := m[key].(type) {
	case int:
		return v
	case int64:
		return int(v)
	case float64:
		return int(v)
	default:
		return 0
	}
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}
