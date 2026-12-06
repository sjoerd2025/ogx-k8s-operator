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
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	streamInitBufBytes        = 64 * 1024
	streamMaxBufBytes         = 4 * 1024 * 1024
	defaultAnthropicMaxTokens = 1024
)

type circuitState struct {
	failures  int
	openUntil time.Time
	lastError string
}

// Router manages configured providers, model routing, and circuit-breaker failover.
type Router struct {
	providers     []ProviderEntry
	models        []ModelEntry
	httpClient    *http.Client
	cooldown      time.Duration
	tripThreshold int

	mu       sync.RWMutex
	circuits map[string]*circuitState
}

// NewRouter creates a Router with circuit-breaker health tracking.
func NewRouter(cfg Config, httpClient *http.Client) *Router {
	timeout := cfg.UpstreamTimeout
	if timeout <= 0 {
		timeout = DefaultUpstreamTimeout
	}
	if httpClient == nil {
		httpClient = &http.Client{Timeout: timeout}
	}
	cooldown := cfg.CircuitCooldown
	if cooldown <= 0 {
		cooldown = DefaultCircuitCooldown
	}
	threshold := cfg.TripThreshold
	if threshold <= 0 {
		threshold = DefaultTripThreshold
	}

	return &Router{
		providers:     append([]ProviderEntry(nil), cfg.Providers...),
		models:        append([]ModelEntry(nil), cfg.Models...),
		httpClient:    httpClient,
		cooldown:      cooldown,
		tripThreshold: threshold,
		circuits:      make(map[string]*circuitState),
	}
}

// Providers returns all configured providers with current health status.
func (r *Router) Providers() []ProviderEntry {
	return append([]ProviderEntry(nil), r.providers...)
}

// ProviderHealth returns the current health status and optional message for a provider.
func (r *Router) ProviderHealth(providerID string) (string, string) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	st, ok := r.circuits[providerID]
	if !ok || !time.Now().Before(st.openUntil) {
		return "OK", ""
	}
	return "Error", st.lastError
}

// Models returns all registered models.
func (r *Router) Models() []ModelEntry {
	return append([]ModelEntry(nil), r.models...)
}

// ResolveCandidates returns ordered inference providers for a requested model,
// skipping providers with open circuit breakers unless all candidates are tripped.
func (r *Router) ResolveCandidates(model string) ([]ProviderEntry, string) {
	providerHint, resolvedModel := splitModelPrefix(model)
	if providerHint == "" {
		providerHint = r.modelProvider(model)
	}

	var inference []ProviderEntry
	for _, p := range r.providers {
		if (p.API == "inference" || p.API == "") && p.BaseURL != "" {
			inference = append(inference, p)
		}
	}
	if len(inference) == 0 {
		return nil, resolvedModel
	}

	ordered := prioritizeProvider(inference, providerHint)
	healthy := r.filterHealthy(ordered)
	if len(healthy) > 0 {
		return healthy, resolvedModel
	}
	return ordered, resolvedModel
}

func (r *Router) modelProvider(modelID string) string {
	for _, m := range r.models {
		if m.ID == modelID && m.ProviderID != "" {
			return m.ProviderID
		}
	}
	return ""
}

func splitModelPrefix(model string) (string, string) {
	idx := strings.Index(model, "/")
	if idx <= 0 {
		return "", model
	}
	return model[:idx], model[idx+1:]
}

func prioritizeProvider(providers []ProviderEntry, preferredID string) []ProviderEntry {
	if preferredID == "" {
		return providers
	}
	out := make([]ProviderEntry, 0, len(providers))
	for _, p := range providers {
		if p.ProviderID == preferredID {
			out = append(out, p)
		}
	}
	for _, p := range providers {
		if p.ProviderID != preferredID {
			out = append(out, p)
		}
	}
	return out
}

func (r *Router) filterHealthy(candidates []ProviderEntry) []ProviderEntry {
	r.mu.RLock()
	defer r.mu.RUnlock()

	now := time.Now()
	healthy := make([]ProviderEntry, 0, len(candidates))
	for _, p := range candidates {
		st, ok := r.circuits[p.ProviderID]
		if !ok || !now.Before(st.openUntil) {
			healthy = append(healthy, p)
		}
	}
	return healthy
}

// RecordSuccess resets a provider's failure counter.
func (r *Router) RecordSuccess(providerID string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.circuits, providerID)
}

// RecordFailure increments a provider's failure counter and trips its circuit
// breaker once the threshold is reached.
func (r *Router) RecordFailure(providerID, errMsg string) {
	r.mu.Lock()
	defer r.mu.Unlock()

	st, ok := r.circuits[providerID]
	if !ok {
		st = &circuitState{}
		r.circuits[providerID] = st
	}
	st.failures++
	st.lastError = errMsg
	if st.failures >= r.tripThreshold {
		st.openUntil = time.Now().Add(r.cooldown)
	}
}

// ForwardJSON sends a JSON request across ordered candidate providers with failover
// on transport errors, 429, or 5xx responses.
func (r *Router) ForwardJSON(
	ctx context.Context,
	candidates []ProviderEntry,
	openaiPath string,
	payload map[string]any,
	resolvedModel string,
	redactor *RedactionSession,
) (int, []byte, string, error) {
	if len(candidates) == 0 {
		return http.StatusBadGateway, nil, "", errors.New("failed to route request: no inference providers configured")
	}

	var lastStatus int
	var lastBody []byte
	var lastErr error

	for _, provider := range candidates {
		status, body, err := r.callProviderJSON(ctx, provider, openaiPath, payload, resolvedModel, redactor)
		if err != nil {
			r.RecordFailure(provider.ProviderID, err.Error())
			lastErr = err
			continue
		}
		if shouldFailoverStatus(status) {
			r.RecordFailure(provider.ProviderID, fmt.Sprintf("upstream returned HTTP %d", status))
			lastStatus = status
			lastBody = body
			lastErr = fmt.Errorf("failed to call provider %q: upstream returned HTTP %d", provider.ProviderID, status)
			continue
		}
		r.RecordSuccess(provider.ProviderID)
		return status, body, provider.ProviderID, nil
	}

	if lastStatus != 0 {
		return lastStatus, lastBody, "", nil
	}
	return http.StatusBadGateway, nil, "", fmt.Errorf("failed to forward request to all providers: %w", lastErr)
}

func (r *Router) callProviderJSON(
	ctx context.Context,
	provider ProviderEntry,
	openaiPath string,
	payload map[string]any,
	resolvedModel string,
	redactor *RedactionSession,
) (int, []byte, error) {
	if provider.ProviderType == providerTypeAnthropic && openaiPath == "/chat/completions" {
		return r.callAnthropicFromOpenAI(ctx, provider, payload, resolvedModel, redactor)
	}

	bodyBytes, err := marshalAndRedactPayload(payload, resolvedModel, false, redactor)
	if err != nil {
		return 0, nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, joinUpstreamURL(provider.BaseURL, openaiPath), bytes.NewReader(bodyBytes))
	if err != nil {
		return 0, nil, fmt.Errorf("failed to create upstream request: %w", err)
	}
	applyProviderRequestHeaders(req, provider)

	status, respBytes, err := r.doAndReadBody(req)
	if err != nil {
		return 0, nil, err
	}
	if redactor != nil && status < http.StatusBadRequest {
		respBytes = []byte(redactor.Restore(string(respBytes)))
	}
	return status, respBytes, nil
}

func marshalAndRedactPayload(payload map[string]any, resolvedModel string, forceStream bool, redactor *RedactionSession) ([]byte, error) {
	cloned := clonePayload(payload)
	if resolvedModel != "" {
		cloned["model"] = resolvedModel
	}
	if forceStream {
		cloned["stream"] = true
	}
	bodyBytes, err := json.Marshal(cloned)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal upstream request: %w", err)
	}
	if redactor != nil {
		bodyBytes = []byte(redactor.Redact(string(bodyBytes)))
	}
	return bodyBytes, nil
}

func (r *Router) doAndReadBody(req *http.Request) (int, []byte, error) {
	resp, err := r.httpClient.Do(req)
	if err != nil {
		return 0, nil, fmt.Errorf("failed to send upstream request: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	respBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return 0, nil, fmt.Errorf("failed to read upstream response: %w", err)
	}
	return resp.StatusCode, respBytes, nil
}

// StreamChat proxies an SSE streaming chat completion from the first healthy provider,
// restoring any redacted placeholders line-by-line before flushing to the caller.
func (r *Router) StreamChat(
	ctx context.Context,
	w http.ResponseWriter,
	candidates []ProviderEntry,
	payload map[string]any,
	resolvedModel string,
	redactor *RedactionSession,
) (string, error) {
	if len(candidates) == 0 {
		return "", errors.New("failed to stream chat: no inference providers configured")
	}

	bodyBytes, err := marshalAndRedactPayload(payload, resolvedModel, true, redactor)
	if err != nil {
		return "", err
	}

	resp, providerID, err := r.openStreamWithFailover(ctx, candidates, "/chat/completions", bodyBytes)
	if err != nil {
		return "", err
	}
	defer func() { _ = resp.Body.Close() }()

	writeStreamHeaders(w, resp.StatusCode, providerID, redactor)
	if err := pipeStreamLines(w, resp.Body, redactor); err != nil {
		return providerID, err
	}
	return providerID, nil
}

func writeStreamHeaders(w http.ResponseWriter, status int, providerID string, redactor *RedactionSession) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Ogx-Provider", providerID)
	if redactor != nil && redactor.Count() > 0 {
		w.Header().Set("X-Ogx-Redacted-Count", strconv.Itoa(redactor.Count()))
	}
	w.WriteHeader(status)
}

func pipeStreamLines(w http.ResponseWriter, body io.Reader, redactor *RedactionSession) error {
	flusher, canFlush := w.(http.Flusher)
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 0, streamInitBufBytes), streamMaxBufBytes)
	for scanner.Scan() {
		line := scanner.Text()
		if redactor != nil {
			line = redactor.Restore(line)
		}
		_, _ = io.WriteString(w, line+"\n")
		if canFlush {
			flusher.Flush()
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("failed to read upstream stream: %w", err)
	}
	return nil
}

func (r *Router) openStreamWithFailover(
	ctx context.Context,
	candidates []ProviderEntry,
	path string,
	bodyBytes []byte,
) (*http.Response, string, error) {
	var lastErr error
	for _, provider := range candidates {
		targetURL := joinUpstreamURL(provider.BaseURL, path)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, targetURL, bytes.NewReader(bodyBytes))
		if err != nil {
			lastErr = err
			continue
		}
		applyProviderRequestHeaders(req, provider)
		resp, err := r.httpClient.Do(req)
		if err != nil {
			r.RecordFailure(provider.ProviderID, err.Error())
			lastErr = err
			continue
		}
		if shouldFailoverStatus(resp.StatusCode) {
			_ = resp.Body.Close()
			r.RecordFailure(provider.ProviderID, fmt.Sprintf("upstream returned HTTP %d", resp.StatusCode))
			lastErr = fmt.Errorf("failed to open stream on provider %q: HTTP %d", provider.ProviderID, resp.StatusCode)
			continue
		}
		r.RecordSuccess(provider.ProviderID)
		return resp, provider.ProviderID, nil
	}
	return nil, "", fmt.Errorf("failed to open upstream stream: %w", lastErr)
}

// callAnthropicFromOpenAI translates an OpenAI /v1/chat/completions payload into an
// Anthropic /v1/messages call and translates the response back to OpenAI format.
func (r *Router) callAnthropicFromOpenAI(
	ctx context.Context,
	provider ProviderEntry,
	payload map[string]any,
	resolvedModel string,
	redactor *RedactionSession,
) (int, []byte, error) {
	bodyBytes, err := marshalAndRedactPayload(buildAnthropicRequest(payload, resolvedModel), "", false, redactor)
	if err != nil {
		return 0, nil, err
	}

	targetURL := strings.TrimRight(provider.BaseURL, "/") + "/v1/messages"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, targetURL, bytes.NewReader(bodyBytes))
	if err != nil {
		return 0, nil, fmt.Errorf("failed to create Anthropic request: %w", err)
	}
	applyAnthropicHeaders(req, provider)

	status, respBytes, err := r.doAndReadBody(req)
	if err != nil {
		return 0, nil, err
	}
	if status >= http.StatusBadRequest {
		return status, respBytes, nil
	}
	if redactor != nil {
		respBytes = []byte(redactor.Restore(string(respBytes)))
	}
	translated, err := translateAnthropicToOpenAI(respBytes, resolvedModel)
	if err != nil {
		return 0, nil, err
	}
	return status, translated, nil
}

func applyAnthropicHeaders(req *http.Request, provider ProviderEntry) {
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Anthropic-Version", "2023-06-01")
	if provider.APIKey != "" {
		req.Header.Set("X-Api-Key", provider.APIKey)
	}
	for k, v := range provider.Headers {
		req.Header.Set(k, v)
	}
}

func buildAnthropicRequest(payload map[string]any, model string) map[string]any {
	out := map[string]any{
		"model":      model,
		"max_tokens": defaultAnthropicMaxTokens,
	}
	if mt, ok := payload["max_tokens"]; ok {
		out["max_tokens"] = mt
	}
	if temp, ok := payload["temperature"]; ok {
		out["temperature"] = temp
	}

	var systemParts []string
	var msgs []map[string]any
	if rawMsgs, ok := payload["messages"].([]any); ok {
		for _, item := range rawMsgs {
			m, isMap := item.(map[string]any)
			if !isMap {
				continue
			}
			role, _ := m["role"].(string)
			content, _ := m["content"].(string)
			if role == "system" {
				systemParts = append(systemParts, content)
				continue
			}
			msgs = append(msgs, map[string]any{"role": role, "content": content})
		}
	}
	if len(systemParts) > 0 {
		out["system"] = strings.Join(systemParts, "\n")
	}
	out["messages"] = msgs
	return out
}

func translateAnthropicToOpenAI(body []byte, fallbackModel string) ([]byte, error) {
	var ar struct {
		ID      string `json:"id"`
		Model   string `json:"model"`
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
		StopReason string `json:"stop_reason"`
		Usage      struct {
			InputTokens  int `json:"input_tokens"`
			OutputTokens int `json:"output_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &ar); err != nil {
		return nil, fmt.Errorf("failed to decode Anthropic response: %w", err)
	}

	var textParts []string
	for _, c := range ar.Content {
		if c.Type == "text" {
			textParts = append(textParts, c.Text)
		}
	}
	model := ar.Model
	if model == "" {
		model = fallbackModel
	}
	id := ar.ID
	if id == "" {
		id = newObjectID("chatcmpl")
	}
	openAIResp := map[string]any{
		"id":      id,
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   model,
		"choices": []map[string]any{
			{
				"index": 0,
				"message": map[string]any{
					"role":    "assistant",
					"content": strings.Join(textParts, ""),
				},
				"finish_reason": mapAnthropicStopReason(ar.StopReason),
			},
		},
		"usage": map[string]any{
			"prompt_tokens":     ar.Usage.InputTokens,
			"completion_tokens": ar.Usage.OutputTokens,
			"total_tokens":      ar.Usage.InputTokens + ar.Usage.OutputTokens,
		},
	}
	out, err := json.Marshal(openAIResp)
	if err != nil {
		return nil, fmt.Errorf("failed to encode OpenAI chat response: %w", err)
	}
	return out, nil
}

func mapAnthropicStopReason(reason string) string {
	switch reason {
	case "max_tokens":
		return "length"
	case "tool_use":
		return "tool_calls"
	default:
		return "stop"
	}
}

func joinUpstreamURL(baseURL, openaiPath string) string {
	trimmed := strings.TrimRight(baseURL, "/")
	if strings.HasSuffix(trimmed, "/v1") || strings.HasSuffix(trimmed, "/openai") || strings.HasSuffix(trimmed, "/openapi") {
		return trimmed + openaiPath
	}
	return trimmed + "/v1" + openaiPath
}

func applyProviderRequestHeaders(req *http.Request, provider ProviderEntry) {
	req.Header.Set("Content-Type", "application/json")
	if provider.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+provider.APIKey)
		if strings.EqualFold(provider.ProviderType, providerTypeAzure) {
			req.Header.Set("Api-Key", provider.APIKey)
		}
	}
	for k, v := range provider.Headers {
		req.Header.Set(k, v)
	}
}

func shouldFailoverStatus(status int) bool {
	return status == http.StatusTooManyRequests || status >= http.StatusInternalServerError
}

func clonePayload(src map[string]any) map[string]any {
	dst := make(map[string]any, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}
