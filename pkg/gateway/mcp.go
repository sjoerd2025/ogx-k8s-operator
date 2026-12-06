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
	"strings"
	"sync/atomic"
)

const (
	mcpProtocolVersion = "2025-03-26"
	mcpSessionHeader   = "Mcp-Session-Id"
	maxMCPToolRounds   = 5
)

// MCPTool describes a tool discovered from a remote MCP server via tools/list.
type MCPTool struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	InputSchema map[string]any `json:"inputSchema,omitempty"`
}

// MCPClient speaks the MCP Streamable HTTP transport (JSON and SSE responses)
// with Bearer/custom header auth and Mcp-Session-Id session tracking.
type MCPClient struct {
	endpoint   string
	authHeader string
	headers    map[string]string
	httpClient *http.Client
	sessionID  string
	nextID     atomic.Int64
}

// NewMCPClient constructs a Streamable HTTP MCP client for a remote server
// (such as an Arcade MCP Gateway or Muster MCP endpoint).
func NewMCPClient(endpoint, authorization string, headers map[string]string, httpClient *http.Client) *MCPClient {
	if httpClient == nil {
		httpClient = &http.Client{Timeout: DefaultUpstreamTimeout}
	}
	authHeader := strings.TrimSpace(authorization)
	if authHeader != "" && !strings.Contains(authHeader, " ") {
		authHeader = "Bearer " + authHeader
	}
	return &MCPClient{
		endpoint:   strings.TrimSpace(endpoint),
		authHeader: authHeader,
		headers:    headers,
		httpClient: httpClient,
	}
}

// Initialize performs the MCP JSON-RPC initialize handshake and records any
// Mcp-Session-Id returned by the server.
func (c *MCPClient) Initialize(ctx context.Context) error {
	params := map[string]any{
		"protocolVersion": mcpProtocolVersion,
		"capabilities":    map[string]any{},
		"clientInfo": map[string]string{
			"name":    "ogx-gateway",
			"version": DefaultVersion,
		},
	}
	_, err := c.call(ctx, "initialize", params)
	if err != nil {
		return fmt.Errorf("failed to initialize MCP session with %q: %w", c.endpoint, err)
	}
	return nil
}

// ListTools discovers tools advertised by the remote MCP server via tools/list.
func (c *MCPClient) ListTools(ctx context.Context) ([]MCPTool, error) {
	if err := c.Initialize(ctx); err != nil {
		return nil, err
	}
	raw, err := c.call(ctx, "tools/list", map[string]any{})
	if err != nil {
		return nil, fmt.Errorf("failed to list MCP tools from %q: %w", c.endpoint, err)
	}
	var res struct {
		Tools []MCPTool `json:"tools"`
	}
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("failed to decode MCP tools/list response: %w", err)
	}
	return res.Tools, nil
}

// CallTool invokes a named tool on the remote MCP server via tools/call and
// returns its flattened textual content.
func (c *MCPClient) CallTool(ctx context.Context, name string, args map[string]any) (string, error) {
	if c.sessionID == "" {
		if err := c.Initialize(ctx); err != nil {
			return "", err
		}
	}
	if args == nil {
		args = map[string]any{}
	}
	raw, err := c.call(ctx, "tools/call", map[string]any{
		"name":      name,
		"arguments": args,
	})
	if err != nil {
		return "", fmt.Errorf("failed to invoke MCP tool %q: %w", name, err)
	}
	return extractMCPToolText(raw), nil
}

func (c *MCPClient) call(ctx context.Context, method string, params any) (json.RawMessage, error) {
	rpcReq := map[string]any{
		"jsonrpc": "2.0",
		"id":      c.nextID.Add(1),
		"method":  method,
		"params":  params,
	}
	bodyBytes, err := json.Marshal(rpcReq)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal MCP request %q: %w", method, err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, fmt.Errorf("failed to create MCP HTTP request: %w", err)
	}
	c.applyHeaders(req)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to execute MCP HTTP request: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if sid := resp.Header.Get(mcpSessionHeader); sid != "" {
		c.sessionID = sid
	}
	respBytes, err := io.ReadAll(io.LimitReader(resp.Body, maxRequestBodyBytes))
	if err != nil {
		return nil, fmt.Errorf("failed to read MCP HTTP response: %w", err)
	}
	if resp.StatusCode >= http.StatusBadRequest {
		return nil, fmt.Errorf("failed to call MCP method %q: HTTP %d: %s", method, resp.StatusCode, strings.TrimSpace(string(respBytes)))
	}

	return parseMCPResponseEnvelope(resp.Header.Get("Content-Type"), respBytes)
}

func (c *MCPClient) applyHeaders(req *http.Request) {
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	if c.authHeader != "" {
		req.Header.Set("Authorization", c.authHeader)
	}
	if c.sessionID != "" {
		req.Header.Set(mcpSessionHeader, c.sessionID)
	}
	for k, v := range c.headers {
		req.Header.Set(k, v)
	}
}

func parseMCPResponseEnvelope(contentType string, body []byte) (json.RawMessage, error) {
	payload := body
	if strings.Contains(strings.ToLower(contentType), "text/event-stream") {
		extracted, ok := extractLastSSEData(body)
		if !ok {
			return nil, errors.New("failed to parse MCP SSE response: no data frame found")
		}
		payload = extracted
	}

	var env struct {
		Result json.RawMessage `json:"result"`
		Error  *struct {
			Code    int    `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(payload, &env); err != nil {
		return nil, fmt.Errorf("failed to decode MCP JSON-RPC envelope: %w", err)
	}
	if env.Error != nil {
		return nil, fmt.Errorf("failed to execute MCP RPC (code %d): %s", env.Error.Code, env.Error.Message)
	}
	return env.Result, nil
}

func extractLastSSEData(body []byte) ([]byte, bool) {
	scanner := bufio.NewScanner(bytes.NewReader(body))
	var last []byte
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if strings.HasPrefix(line, "data:") {
			data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if data != "" && data != "[DONE]" {
				last = []byte(data)
			}
		}
	}
	return last, len(last) > 0
}

func extractMCPToolText(raw json.RawMessage) string {
	var res struct {
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.Unmarshal(raw, &res); err != nil || len(res.Content) == 0 {
		return string(raw)
	}
	parts := make([]string, 0, len(res.Content))
	for _, item := range res.Content {
		if item.Text != "" {
			parts = append(parts, item.Text)
		}
	}
	if len(parts) == 0 {
		return string(raw)
	}
	return strings.Join(parts, "\n")
}

// mcpToolBinding maps a discovered tool name to the MCPClient that owns it.
type mcpToolBinding struct {
	client *MCPClient
	tool   MCPTool
}

func (s *Server) discoverMCPToolsForPayload(ctx context.Context, payload map[string]any) ([]any, map[string]mcpToolBinding, error) {
	specs := s.extractMCPToolSpecs(payload["tools"])
	if len(specs) == 0 {
		return nil, nil, nil
	}

	var openAITools []any
	bindings := make(map[string]mcpToolBinding)
	for _, spec := range specs {
		client := NewMCPClient(spec.serverURL, spec.authorization, spec.headers, s.router.httpClient)
		tools, err := client.ListTools(ctx)
		if err != nil {
			return nil, nil, err
		}
		for _, tool := range tools {
			if len(spec.allowedTools) > 0 && !spec.allowedTools[tool.Name] {
				continue
			}
			bindings[tool.Name] = mcpToolBinding{client: client, tool: tool}
			openAITools = append(openAITools, mcpToolToOpenAIFunction(tool))
		}
	}
	return openAITools, bindings, nil
}

type mcpToolSpec struct {
	serverURL     string
	authorization string
	headers       map[string]string
	allowedTools  map[string]bool
}

func (s *Server) extractMCPToolSpecs(rawTools any) []mcpToolSpec {
	tools, ok := rawTools.([]any)
	if !ok {
		return nil
	}
	var out []mcpToolSpec
	for _, item := range tools {
		toolMap, isMap := item.(map[string]any)
		if !isMap || toolMap["type"] != "mcp" {
			continue
		}
		spec := s.resolveMCPToolSpec(toolMap)
		if spec.serverURL != "" {
			out = append(out, spec)
		}
	}
	return out
}

func (s *Server) resolveMCPToolSpec(toolMap map[string]any) mcpToolSpec {
	spec := mcpToolSpec{
		serverURL:     stringFromMap(toolMap, "server_url"),
		authorization: stringFromMap(toolMap, "authorization"),
		headers:       extractStringMap(toolMap["headers"]),
		allowedTools:  extractStringSet(toolMap["allowed_tools"]),
	}
	if spec.serverURL != "" {
		return spec
	}
	label := firstNonEmpty(stringFromMap(toolMap, "connector_id"), stringFromMap(toolMap, "server_label"))
	if label == "" {
		return spec
	}
	s.spec.mu.RLock()
	conn, ok := s.spec.connectors[label]
	s.spec.mu.RUnlock()
	if !ok {
		return spec
	}
	spec.serverURL = conn.URL
	if spec.authorization == "" {
		spec.authorization = conn.Authorization
	}
	if len(spec.headers) == 0 {
		spec.headers = conn.Headers
	}
	return spec
}

func mcpToolToOpenAIFunction(tool MCPTool) map[string]any {
	params := tool.InputSchema
	if params == nil {
		params = map[string]any{"type": "object", "properties": map[string]any{}}
	}
	return map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":        tool.Name,
			"description": tool.Description,
			"parameters":  params,
		},
	}
}

func extractStringMap(raw any) map[string]string {
	m, ok := raw.(map[string]any)
	if !ok || len(m) == 0 {
		return nil
	}
	out := make(map[string]string, len(m))
	for k, v := range m {
		if s, isStr := v.(string); isStr {
			out[k] = s
		}
	}
	return out
}

func extractStringSet(raw any) map[string]bool {
	items, ok := raw.([]any)
	if !ok || len(items) == 0 {
		return nil
	}
	out := make(map[string]bool, len(items))
	for _, item := range items {
		if s, isStr := item.(string); isStr && s != "" {
			out[s] = true
		}
	}
	return out
}

// runMCPToolLoop executes up to maxMCPToolRounds of LLM -> MCP tools/call -> LLM
// when the upstream chat completion returns tool_calls matching discovered MCP tools.
func (s *Server) runMCPToolLoop(
	ctx context.Context,
	candidates []ProviderEntry,
	chatPayload map[string]any,
	resolvedModel string,
	redactor *RedactionSession,
	bindings map[string]mcpToolBinding,
) (int, []byte, string, error) {
	status, body, providerID, err := s.router.ForwardJSON(ctx, candidates, "/chat/completions", chatPayload, resolvedModel, redactor)
	if err != nil || status >= http.StatusBadRequest || len(bindings) == 0 {
		return status, body, providerID, err
	}

	for range maxMCPToolRounds {
		assistantMsg, calls := extractOpenAIToolCalls(body)
		if len(calls) == 0 {
			return status, body, providerID, nil
		}
		toolMsgs, execErr := executeMCPToolCalls(ctx, calls, bindings)
		if execErr != nil {
			return http.StatusBadGateway, nil, providerID, execErr
		}
		appendChatMessages(chatPayload, assistantMsg, toolMsgs)
		status, body, providerID, err = s.router.ForwardJSON(ctx, candidates, "/chat/completions", chatPayload, resolvedModel, redactor)
		if err != nil || status >= http.StatusBadRequest {
			return status, body, providerID, err
		}
	}
	return status, body, providerID, nil
}

type openAIToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

func extractOpenAIToolCalls(body []byte) (map[string]any, []openAIToolCall) {
	var cc struct {
		Choices []struct {
			Message struct {
				Role      string           `json:"role"`
				Content   any              `json:"content"`
				ToolCalls []openAIToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &cc); err != nil || len(cc.Choices) == 0 {
		return nil, nil
	}
	msg := cc.Choices[0].Message
	if len(msg.ToolCalls) == 0 {
		return nil, nil
	}
	return map[string]any{
		"role":       "assistant",
		"content":    msg.Content,
		"tool_calls": msg.ToolCalls,
	}, msg.ToolCalls
}

func executeMCPToolCalls(ctx context.Context, calls []openAIToolCall, bindings map[string]mcpToolBinding) ([]any, error) {
	results := make([]any, 0, len(calls))
	for _, call := range calls {
		binding, ok := bindings[call.Function.Name]
		if !ok {
			return nil, fmt.Errorf("failed to execute tool call: unknown MCP tool %q", call.Function.Name)
		}
		var args map[string]any
		if strings.TrimSpace(call.Function.Arguments) != "" {
			if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
				return nil, fmt.Errorf("failed to decode arguments for MCP tool %q: %w", call.Function.Name, err)
			}
		}
		output, err := binding.client.CallTool(ctx, call.Function.Name, args)
		if err != nil {
			return nil, err
		}
		results = append(results, map[string]any{
			"role":         "tool",
			"tool_call_id": call.ID,
			"name":         call.Function.Name,
			"content":      output,
		})
	}
	return results, nil
}

func appendChatMessages(chatPayload map[string]any, assistantMsg map[string]any, toolMsgs []any) {
	msgs, _ := chatPayload["messages"].([]any)
	msgs = append(msgs, assistantMsg)
	msgs = append(msgs, toolMsgs...)
	chatPayload["messages"] = msgs
}

// handleInvokeToolRuntime exposes POST /v1/tool-runtime/invoke for direct MCP connector tool execution.
func (s *Server) handleInvokeToolRuntime(w http.ResponseWriter, r *http.Request) {
	var req struct {
		ToolName    string         `json:"tool_name"`
		ConnectorID string         `json:"connector_id"`
		ServerURL   string         `json:"server_url"`
		Auth        string         `json:"authorization"`
		Kwargs      map[string]any `json:"kwargs"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode tool invoke request: %v", err))
		return
	}
	endpoint, auth, headers := s.resolveConnectorEndpoint(req.ConnectorID, req.ServerURL, req.Auth)
	if endpoint == "" || req.ToolName == "" {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "tool_name and server_url or connector_id are required")
		return
	}
	output, err := NewMCPClient(endpoint, auth, headers, s.router.httpClient).CallTool(r.Context(), req.ToolName, req.Kwargs)
	if err != nil {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusBadGateway, "upstream_error", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"content": output})
}

func (s *Server) resolveConnectorEndpoint(connectorID, serverURL, auth string) (string, string, map[string]string) {
	if serverURL != "" {
		return serverURL, auth, nil
	}
	s.spec.mu.RLock()
	conn, ok := s.spec.connectors[connectorID]
	s.spec.mu.RUnlock()
	if !ok {
		return "", "", nil
	}
	if auth == "" {
		auth = conn.Authorization
	}
	return conn.URL, auth, conn.Headers
}
