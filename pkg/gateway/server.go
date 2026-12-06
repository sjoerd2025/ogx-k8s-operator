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
	"crypto/subtle"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

const (
	maxRequestBodyBytes = 32 << 20 // 32 MiB
	maxMultipartMemory  = 16 << 20 // 16 MiB
	readHeaderTimeout   = 15 * time.Second
	shutdownTimeout     = 10 * time.Second
)

type routeDesc struct {
	Method        string   `json:"method"`
	Route         string   `json:"route"`
	ProviderTypes []string `json:"provider_types"`
}

// Server implements the OGX OpenAI-compatible API Gateway HTTP server.
type Server struct {
	cfg    Config
	router *Router
	store  *Store
	ext       *extendedStore
	spec      *specStore
	workflows *workflowStore
	mux       *http.ServeMux

	totalRequests    atomic.Int64
	errorRequests    atomic.Int64
	redactedValues   atomic.Int64
	streamingStreams atomic.Int64
}

// NewServer constructs an OGX API Gateway Server ready to serve HTTP/HTTPS traffic.
func NewServer(cfg Config, httpClient *http.Client) *Server {
	if cfg.ListenAddr == "" {
		cfg.ListenAddr = DefaultListenAddr
	}
	if cfg.Version == "" {
		cfg.Version = DefaultVersion
	}
	if httpClient == nil && cfg.SPIFFE.X509Source != nil && cfg.SPIFFE.OutboundMTLS {
		if spiffeClient, err := NewSPIFFEHTTPClient(cfg.SPIFFE.X509Source, cfg.SPIFFE.X509Source, cfg.SPIFFE, cfg.UpstreamTimeout); err == nil {
			httpClient = spiffeClient
		}
	}

	s := &Server{
		cfg:    cfg,
		router: NewRouter(cfg, httpClient),
		store:  NewStore(),
		ext:       newExtendedStore(),
		spec:      newSpecStore(),
		workflows: newWorkflowStore(cfg.Workflows),
		mux:       http.NewServeMux(),
	}
	for _, c := range cfg.Connectors {
		s.spec.connectors[c.ConnectorID] = c
	}
	s.registerRoutes()
	s.registerExtendedRoutes()
	s.registerSpecRoutes()
	s.registerWorkflowRoutes()
	return s
}

// Handler returns the root HTTP handler with middleware (request ID, auth, metrics).
func (s *Server) Handler() http.Handler {
	return s.withMiddleware(s.mux)
}

// ListenAndServe starts the HTTP/HTTPS server and shuts down gracefully when ctx cancels.
// When SPIFFE X.509-SVID mTLS is enabled, it connects to the Workload API (or uses
// the injected X509Source) for live-rotating TLS 1.2+ mTLS and optional outbound mTLS.
func (s *Server) ListenAndServe(ctx context.Context) error {
	tlsCfg, cleanup, useSPIFFETLS, err := s.configureServerTLS(ctx)
	if err != nil {
		return err
	}
	defer cleanup()

	httpSrv := &http.Server{
		Addr:              s.cfg.ListenAddr,
		Handler:           s.Handler(),
		ReadHeaderTimeout: readHeaderTimeout,
		TLSConfig:         tlsCfg,
	}

	errCh := make(chan error, 1)
	go func() {
		serveErr := s.serveHTTP(httpSrv, useSPIFFETLS)
		if serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			errCh <- fmt.Errorf("failed to serve OGX gateway: %w", serveErr)
		}
		close(errCh)
	}()

	select {
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), shutdownTimeout)
		defer cancel()
		if shutdownErr := httpSrv.Shutdown(shutdownCtx); shutdownErr != nil {
			return fmt.Errorf("failed to shut down OGX gateway gracefully: %w", shutdownErr)
		}
		return nil
	case serveErr := <-errCh:
		return serveErr
	}
}

func (s *Server) serveHTTP(httpSrv *http.Server, useSPIFFETLS bool) error {
	if useSPIFFETLS {
		return httpSrv.ListenAndServeTLS("", "")
	}
	if s.cfg.TLSCertFile != "" && s.cfg.TLSKeyFile != "" {
		return httpSrv.ListenAndServeTLS(s.cfg.TLSCertFile, s.cfg.TLSKeyFile)
	}
	return httpSrv.ListenAndServe()
}

func (s *Server) configureServerTLS(ctx context.Context) (*tls.Config, func(), bool, error) {
	noop := func() {}
	if !s.cfg.SPIFFE.Active() {
		return &tls.Config{MinVersion: tls.VersionTLS12}, noop, false, nil
	}

	source := s.cfg.SPIFFE.X509Source
	cleanup := noop
	if source == nil {
		wlSource, err := NewWorkloadAPIX509Source(ctx, s.cfg.SPIFFE.SocketPath)
		if err != nil {
			return nil, noop, false, err
		}
		source = wlSource
		cleanup = func() { _ = wlSource.Close() }
	}

	tlsCfg, err := BuildSPIFFEServerTLSConfig(source, source, s.cfg.SPIFFE)
	if err != nil {
		cleanup()
		return nil, noop, false, err
	}
	if s.cfg.SPIFFE.OutboundMTLS {
		outClient, clientErr := NewSPIFFEHTTPClient(source, source, s.cfg.SPIFFE, s.cfg.UpstreamTimeout)
		if clientErr != nil {
			cleanup()
			return nil, noop, false, clientErr
		}
		s.router.httpClient = outClient
	}
	return tlsCfg, cleanup, true, nil
}

type routeBinding struct {
	pattern string
	handler http.HandlerFunc
}

func (s *Server) bindRoutes(bindings []routeBinding) {
	for _, b := range bindings {
		s.mux.HandleFunc(b.pattern, b.handler)
	}
}

func (s *Server) registerRoutes() {
	s.bindRoutes([]routeBinding{
		// Inspection & discovery (compatible with ogx-client-go / pkg/ogxclient)
		{"GET /v1/health", s.handleHealth},
		{"GET /v1/version", s.handleVersion},
		{"GET /v1/providers", s.handleListProviders},
		{"GET /v1/providers/{provider_id}", s.handleGetProvider},
		{"GET /v1/models", s.handleListModels},
		{"GET /v1/models/{model_id...}", s.handleGetModel},
		{"GET /v1/routes", s.handleListRoutes},
		// OpenAI-compatible Inference & Responses
		{"POST /v1/chat/completions", s.handleChatCompletions},
		{"POST /v1/completions", s.handleCompletions},
		{"POST /v1/embeddings", s.handleEmbeddings},
		{"POST /v1/responses", s.handleCreateResponse},
		{"GET /v1/responses", s.handleListResponses},
		{"GET /v1/responses/{response_id}", s.handleGetResponse},
		{"DELETE /v1/responses/{response_id}", s.handleDeleteResponse},
		// Anthropic native passthrough
		{"POST /v1/messages", s.handleAnthropicMessages},
		// Files API
		{"POST /v1/files", s.handleUploadFile},
		{"GET /v1/files", s.handleListFiles},
		{"GET /v1/files/{file_id}", s.handleGetFile},
		{"GET /v1/files/{file_id}/content", s.handleGetFileContent},
		{"DELETE /v1/files/{file_id}", s.handleDeleteFile},
		// Vector Stores API
		{"POST /v1/vector_stores", s.handleCreateVectorStore},
		{"GET /v1/vector_stores", s.handleListVectorStores},
		{"GET /v1/vector_stores/{vector_store_id}", s.handleGetVectorStore},
		{"DELETE /v1/vector_stores/{vector_store_id}", s.handleDeleteVectorStore},
		{"POST /v1/vector_stores/{vector_store_id}/search", s.handleSearchVectorStore},
		// Observability
		{"GET /metrics", s.handleMetrics},
	})
}

func (s *Server) withMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.totalRequests.Add(1)

		reqID := r.Header.Get("X-Request-Id")
		if reqID == "" {
			reqID = newObjectID("req")
		}
		w.Header().Set("X-Request-Id", reqID)
		if spiffeID := PeerSPIFFEID(r); spiffeID != "" {
			w.Header().Set("X-Ogx-Client-Spiffe-Id", spiffeID)
		}

		if s.requiresAuth(r.URL.Path) && !s.authorize(r) {
			s.errorRequests.Add(1)
			writeAPIError(w, http.StatusUnauthorized, "authentication_error", "invalid or missing API key")
			return
		}

		next.ServeHTTP(w, r)
	})
}

func (s *Server) requiresAuth(path string) bool {
	if s.cfg.APIKey == "" {
		return false
	}
	return path != "/v1/health" && path != "/metrics"
}

func (s *Server) authorize(r *http.Request) bool {
	auth := strings.TrimSpace(r.Header.Get("Authorization"))
	token := strings.TrimPrefix(auth, "Bearer ")
	if token == auth {
		token = strings.TrimSpace(r.Header.Get("X-Api-Key"))
	}
	return subtle.ConstantTimeCompare([]byte(token), []byte(s.cfg.APIKey)) == 1
}

func (s *Server) shouldRedact(r *http.Request) bool {
	hdr := strings.ToLower(strings.TrimSpace(r.Header.Get("X-Ogx-Privacy")))
	if hdr == "redact" || hdr == "on" || hdr == "true" {
		return true
	}
	if hdr == "off" || hdr == "false" {
		return false
	}
	return s.cfg.PrivacyRedact
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "OK"})
}

func (s *Server) handleVersion(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"version": s.cfg.Version})
}

func (s *Server) handleListProviders(w http.ResponseWriter, _ *http.Request) {
	providers := s.router.Providers()
	out := make([]map[string]any, 0, len(providers))
	for _, p := range providers {
		out = append(out, s.providerResponse(p))
	}
	writeJSON(w, http.StatusOK, map[string]any{"data": out})
}

func (s *Server) handleGetProvider(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("provider_id")
	for _, p := range s.router.Providers() {
		if p.ProviderID == id {
			writeJSON(w, http.StatusOK, s.providerResponse(p))
			return
		}
	}
	writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("provider %q not found", id))
}

func (s *Server) providerResponse(p ProviderEntry) map[string]any {
	status, msg := s.router.ProviderHealth(p.ProviderID)
	health := map[string]string{"status": status}
	if msg != "" {
		health["message"] = msg
	}
	cfg := p.RawConfig
	if cfg == nil {
		cfg = map[string]interface{}{}
	}
	return map[string]any{
		"api":           p.API,
		"provider_id":   p.ProviderID,
		"provider_type": p.ProviderType,
		"config":        cfg,
		"health":        health,
	}
}

func (s *Server) handleListModels(w http.ResponseWriter, r *http.Request) {
	seen := make(map[string]bool)
	models := s.router.Models()
	data := make([]map[string]any, 0, len(models))
	for _, m := range models {
		seen[m.ID] = true
		data = append(data, map[string]any{
			"id":          m.ID,
			"object":      "model",
			"owned_by":    m.ProviderID,
			"provider_id": m.ProviderID,
			"model_type":  m.ModelType,
		})
	}
	for _, discovered := range s.discoverUpstreamModels(r.Context()) {
		id, _ := discovered["id"].(string)
		if id == "" || seen[id] {
			continue
		}
		seen[id] = true
		data = append(data, discovered)
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
}

func (s *Server) discoverUpstreamModels(ctx context.Context) []map[string]any {
	providers := s.router.Providers()
	out := make([]map[string]any, 0, len(providers))
	for _, p := range providers {
		out = append(out, s.fetchProviderModels(ctx, p)...)
	}
	return out
}

func (s *Server) fetchProviderModels(ctx context.Context, p ProviderEntry) []map[string]any {
	if (p.API != "inference" && p.API != "") || p.BaseURL == "" || p.ProviderType == providerTypeAnthropic {
		return nil
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, joinUpstreamURL(p.BaseURL, "/models"), nil)
	if err != nil {
		return nil
	}
	applyProviderRequestHeaders(req, p)
	status, body, err := s.router.doAndReadBody(req)
	if err != nil || status != http.StatusOK {
		return nil
	}
	var env struct {
		Data []map[string]any `json:"data"`
	}
	if json.Unmarshal(body, &env) != nil {
		return nil
	}
	for _, item := range env.Data {
		item["provider_id"] = p.ProviderID
	}
	return env.Data
}

func (s *Server) handleGetModel(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("model_id")
	for _, m := range s.router.Models() {
		if m.ID == id {
			writeJSON(w, http.StatusOK, map[string]any{
				"id":          m.ID,
				"object":      "model",
				"owned_by":    m.ProviderID,
				"provider_id": m.ProviderID,
				"model_type":  m.ModelType,
			})
			return
		}
	}
	writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("model %q not found", id))
}

func (s *Server) handleListRoutes(w http.ResponseWriter, _ *http.Request) {
	routes := []routeDesc{
		{Method: http.MethodGet, Route: "/v1/health", ProviderTypes: []string{"inline::gateway"}},
		{Method: http.MethodGet, Route: "/v1/version", ProviderTypes: []string{"inline::gateway"}},
		{Method: http.MethodGet, Route: "/v1/providers", ProviderTypes: []string{"inline::gateway"}},
		{Method: http.MethodGet, Route: "/v1/models", ProviderTypes: []string{"inline::gateway"}},
		{Method: http.MethodPost, Route: "/v1/chat/completions", ProviderTypes: []string{"inference"}},
		{Method: http.MethodPost, Route: "/v1/completions", ProviderTypes: []string{"inference"}},
		{Method: http.MethodPost, Route: "/v1/embeddings", ProviderTypes: []string{"inference"}},
		{Method: http.MethodPost, Route: "/v1/responses", ProviderTypes: []string{"responses"}},
		{Method: http.MethodPost, Route: "/v1/messages", ProviderTypes: []string{"inference"}},
		{Method: http.MethodPost, Route: "/v1/files", ProviderTypes: []string{"files"}},
		{Method: http.MethodPost, Route: "/v1/vector_stores", ProviderTypes: []string{"vector_io"}},
	}
	writeJSON(w, http.StatusOK, map[string]any{"data": routes})
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	payload, err := decodeJSONMap(r)
	if err != nil {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}

	model, _ := payload["model"].(string)
	candidates, resolvedModel := s.router.ResolveCandidates(model)

	var redactor *RedactionSession
	if s.shouldRedact(r) {
		redactor = NewRedactionSession()
	}

	if stream, _ := payload["stream"].(bool); stream {
		s.streamingStreams.Add(1)
		_, streamErr := s.router.StreamChat(r.Context(), w, candidates, payload, resolvedModel, redactor)
		if redactor != nil {
			s.redactedValues.Add(int64(redactor.Count()))
		}
		if streamErr != nil {
			s.errorRequests.Add(1)
			writeAPIError(w, http.StatusBadGateway, "upstream_error", streamErr.Error())
		}
		return
	}

	s.proxyInferenceJSON(w, r, candidates, "/chat/completions", payload, resolvedModel, redactor)
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	s.handleStandardInference(w, r, "/completions")
}

func (s *Server) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	s.handleStandardInference(w, r, "/embeddings")
}

func (s *Server) handleAnthropicMessages(w http.ResponseWriter, r *http.Request) {
	s.handleStandardInference(w, r, "/messages")
}

func (s *Server) handleStandardInference(w http.ResponseWriter, r *http.Request, path string) {
	payload, err := decodeJSONMap(r)
	if err != nil {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	model, _ := payload["model"].(string)
	candidates, resolvedModel := s.router.ResolveCandidates(model)

	var redactor *RedactionSession
	if s.shouldRedact(r) {
		redactor = NewRedactionSession()
	}
	s.proxyInferenceJSON(w, r, candidates, path, payload, resolvedModel, redactor)
}

func (s *Server) proxyInferenceJSON(
	w http.ResponseWriter,
	r *http.Request,
	candidates []ProviderEntry,
	path string,
	payload map[string]any,
	resolvedModel string,
	redactor *RedactionSession,
) {
	status, body, providerID, err := s.router.ForwardJSON(r.Context(), candidates, path, payload, resolvedModel, redactor)
	if redactor != nil && redactor.Count() > 0 {
		s.redactedValues.Add(int64(redactor.Count()))
		w.Header().Set("X-Ogx-Redacted-Count", strconv.Itoa(redactor.Count()))
	}
	if err != nil {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusBadGateway, "upstream_error", err.Error())
		return
	}
	if providerID != "" {
		w.Header().Set("X-Ogx-Provider", providerID)
	}
	if path == "/chat/completions" && status == http.StatusOK {
		s.recordChatCompletion(payload, body)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

func (s *Server) recordChatCompletion(reqPayload map[string]any, respBody []byte) {
	var parsed map[string]any
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return
	}
	id, _ := parsed["id"].(string)
	if id == "" {
		return
	}
	var msgs []any
	if rawMsgs, ok := reqPayload["messages"].([]any); ok {
		msgs = append([]any(nil), rawMsgs...)
	}
	s.spec.mu.Lock()
	s.spec.completions[id] = parsed
	s.spec.completionMsgs[id] = msgs
	s.spec.mu.Unlock()
}

func (s *Server) prepareResponseChatPayload(ctx context.Context, payload map[string]any) (map[string]any, map[string]mcpToolBinding, error) {
	ragContext := s.buildFileSearchContext(payload)
	chatPayload := responseInputToChatPayload(payload, ragContext)

	mcpTools, mcpBindings, err := s.discoverMCPToolsForPayload(ctx, payload)
	if err != nil {
		return nil, nil, err
	}
	if len(mcpTools) > 0 {
		chatPayload["tools"] = mcpTools
	}
	return chatPayload, mcpBindings, nil
}

func (s *Server) handleCreateResponse(w http.ResponseWriter, r *http.Request) {
	payload, err := decodeJSONMap(r)
	if err != nil {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}

	chatPayload, mcpBindings, mcpErr := s.prepareResponseChatPayload(r.Context(), payload)
	if mcpErr != nil {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusBadGateway, "upstream_error", mcpErr.Error())
		return
	}

	model, _ := payload["model"].(string)
	candidates, resolvedModel := s.router.ResolveCandidates(model)

	var redactor *RedactionSession
	if s.shouldRedact(r) {
		redactor = NewRedactionSession()
	}

	status, body, providerID, err := s.runMCPToolLoop(r.Context(), candidates, chatPayload, resolvedModel, redactor, mcpBindings)
	if redactor != nil && redactor.Count() > 0 {
		s.redactedValues.Add(int64(redactor.Count()))
		w.Header().Set("X-Ogx-Redacted-Count", strconv.Itoa(redactor.Count()))
	}
	if err != nil {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusBadGateway, "upstream_error", err.Error())
		return
	}
	if status >= http.StatusBadRequest {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write(body)
		return
	}

	stored, convErr := chatCompletionToStoredResponse(body, resolvedModel)
	if convErr != nil {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusBadGateway, "upstream_error", convErr.Error())
		return
	}
	s.store.SaveResponse(stored)
	s.recordResponseInputs(stored.ID, payload["input"])
	if providerID != "" {
		w.Header().Set("X-Ogx-Provider", providerID)
	}
	writeJSON(w, http.StatusOK, stored)
}

func (s *Server) recordResponseInputs(respID string, rawInput any) {
	var items []any
	switch v := rawInput.(type) {
	case string:
		items = []any{map[string]any{"type": "message", "role": "user", "content": v}}
	case []any:
		items = append([]any(nil), v...)
	}
	s.spec.mu.Lock()
	s.spec.responseInputs[respID] = items
	s.spec.mu.Unlock()
}

func (s *Server) buildFileSearchContext(payload map[string]any) string {
	vsIDs := extractFileSearchVectorStoreIDs(payload["tools"])
	if len(vsIDs) == 0 {
		return ""
	}
	query := extractInputQuery(payload["input"])
	if query == "" {
		return ""
	}
	var snippets []string
	for _, id := range vsIDs {
		results, ok := s.store.SearchVectorStore(id, query, 0)
		if !ok {
			continue
		}
		for _, res := range results {
			for _, c := range res.Content {
				if c.Text != "" {
					snippets = append(snippets, fmt.Sprintf("[%s] %s", res.FileID, c.Text))
				}
			}
		}
	}
	if len(snippets) == 0 {
		return ""
	}
	return "Relevant retrieved context from file_search:\n" + strings.Join(snippets, "\n")
}

func extractFileSearchVectorStoreIDs(rawTools any) []string {
	tools, ok := rawTools.([]any)
	if !ok {
		return nil
	}
	var ids []string
	for _, item := range tools {
		toolMap, isMap := item.(map[string]any)
		if !isMap || toolMap["type"] != "file_search" {
			continue
		}
		rawIDs, hasIDs := toolMap["vector_store_ids"].([]any)
		if !hasIDs {
			continue
		}
		for _, rawID := range rawIDs {
			if id, isStr := rawID.(string); isStr && id != "" {
				ids = append(ids, id)
			}
		}
	}
	return ids
}

func extractInputQuery(rawInput any) string {
	if s, ok := rawInput.(string); ok {
		return s
	}
	items, ok := rawInput.([]any)
	if !ok {
		return ""
	}
	var parts []string
	for _, item := range items {
		m, isMap := item.(map[string]any)
		if !isMap {
			continue
		}
		if content, isStr := m["content"].(string); isStr && content != "" {
			parts = append(parts, content)
		}
	}
	return strings.Join(parts, " ")
}

func (s *Server) handleListResponses(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": s.store.ListResponses()})
}

func (s *Server) handleGetResponse(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("response_id")
	resp, ok := s.store.GetResponse(id)
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("response %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleDeleteResponse(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("response_id")
	if !s.store.DeleteResponse(id) {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("response %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"id": id, "object": "response.deleted", "deleted": true})
}

func (s *Server) handleUploadFile(w http.ResponseWriter, r *http.Request) {
	if err := r.ParseMultipartForm(maxMultipartMemory); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to parse multipart upload: %v", err))
		return
	}
	file, header, err := r.FormFile("file")
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "missing multipart field 'file'")
		return
	}
	defer func() { _ = file.Close() }()

	content, err := io.ReadAll(io.LimitReader(file, maxRequestBodyBytes))
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "failed to read uploaded file")
		return
	}
	purpose := r.FormValue("purpose")
	if purpose == "" {
		purpose = "assistants"
	}
	stored := s.store.SaveFile(header.Filename, purpose, content)
	writeJSON(w, http.StatusOK, stored)
}

func (s *Server) handleListFiles(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": s.store.ListFiles()})
}

func (s *Server) handleGetFile(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("file_id")
	f, ok := s.store.GetFile(id)
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("file %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, f)
}

func (s *Server) handleGetFileContent(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("file_id")
	f, ok := s.store.GetFile(id)
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("file %q not found", id))
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(f.Content)
}

func (s *Server) handleDeleteFile(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("file_id")
	if !s.store.DeleteFile(id) {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("file %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"id": id, "object": "file", "deleted": true})
}

func (s *Server) handleCreateVectorStore(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Name     string            `json:"name"`
		FileIDs  []string          `json:"file_ids"`
		Metadata map[string]string `json:"metadata"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode vector store request: %v", err))
		return
	}
	rec := s.store.CreateVectorStore(req.Name, req.FileIDs, req.Metadata)
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleListVectorStores(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": s.store.ListVectorStores()})
}

func (s *Server) handleGetVectorStore(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("vector_store_id")
	rec, ok := s.store.GetVectorStore(id)
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("vector store %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleDeleteVectorStore(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("vector_store_id")
	if !s.store.DeleteVectorStore(id) {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("vector store %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"id": id, "object": "vector_store.deleted", "deleted": true})
}

func (s *Server) handleSearchVectorStore(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("vector_store_id")
	var req struct {
		Query      string `json:"query"`
		MaxResults int    `json:"max_num_results"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode search request: %v", err))
		return
	}
	results, ok := s.store.SearchVectorStore(id, req.Query, req.MaxResults)
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("vector store %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object":       "vector_store.search_results.page",
		"search_query": req.Query,
		"data":         results,
	})
}

func (s *Server) handleMetrics(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_, _ = fmt.Fprintf(w,
		"# HELP ogx_gateway_requests_total Total HTTP requests handled by OGX gateway.\n"+
			"# TYPE ogx_gateway_requests_total counter\n"+
			"ogx_gateway_requests_total %d\n"+
			"# HELP ogx_gateway_errors_total Total failed HTTP requests handled by OGX gateway.\n"+
			"# TYPE ogx_gateway_errors_total counter\n"+
			"ogx_gateway_errors_total %d\n"+
			"# HELP ogx_gateway_privacy_redactions_total Total sensitive values redacted before upstream dispatch.\n"+
			"# TYPE ogx_gateway_privacy_redactions_total counter\n"+
			"ogx_gateway_privacy_redactions_total %d\n"+
			"# HELP ogx_gateway_streams_total Total SSE streaming requests handled.\n"+
			"# TYPE ogx_gateway_streams_total counter\n"+
			"ogx_gateway_streams_total %d\n",
		s.totalRequests.Load(),
		s.errorRequests.Load(),
		s.redactedValues.Load(),
		s.streamingStreams.Load(),
	)
}

func responseInputToChatPayload(payload map[string]any, ragContext string) map[string]any {
	var messages []any
	if instructions, ok := payload["instructions"].(string); ok && instructions != "" {
		messages = append(messages, map[string]any{"role": "system", "content": instructions})
	}
	if ragContext != "" {
		messages = append(messages, map[string]any{"role": "system", "content": ragContext})
	}
	switch input := payload["input"].(type) {
	case string:
		messages = append(messages, map[string]any{"role": "user", "content": input})
	case []any:
		messages = append(messages, input...)
	}
	chat := map[string]any{
		"model":    payload["model"],
		"messages": messages,
	}
	copyOptionalChatFields(payload, chat)
	return chat
}

func copyOptionalChatFields(payload, chat map[string]any) {
	for _, key := range []string{"temperature", "response_format", "reasoning_effort", "tool_choice"} {
		if v, ok := payload[key]; ok {
			chat[key] = v
		}
	}
	if maxTok, ok := payload["max_output_tokens"]; ok {
		chat["max_tokens"] = maxTok
	}
	if reasoning, ok := payload["reasoning"].(map[string]any); ok {
		if effort, hasEffort := reasoning["effort"]; hasEffort {
			chat["reasoning_effort"] = effort
		}
	}
	if textCfg, ok := payload["text"].(map[string]any); ok {
		if format, hasFmt := textCfg["format"]; hasFmt {
			chat["response_format"] = format
		}
	}
}

func chatCompletionToStoredResponse(body []byte, fallbackModel string) (StoredResponse, error) {
	var cc struct {
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage map[string]any `json:"usage"`
	}
	if err := json.Unmarshal(body, &cc); err != nil {
		return StoredResponse{}, fmt.Errorf("failed to parse upstream chat completion: %w", err)
	}
	text := ""
	if len(cc.Choices) > 0 {
		text = cc.Choices[0].Message.Content
	}
	model := cc.Model
	if model == "" {
		model = fallbackModel
	}
	return StoredResponse{
		ID:        newObjectID("resp"),
		Object:    "response",
		CreatedAt: time.Now().Unix(),
		Status:    "completed",
		Model:     model,
		Output: []ResponseOutput{
			{
				ID:     newObjectID("msg"),
				Type:   "message",
				Role:   "assistant",
				Status: "completed",
				Content: []ResponseContent{
					{Type: "output_text", Text: text},
				},
			},
		},
		OutputText: text,
		Usage:      cc.Usage,
	}, nil
}

func decodeJSONMap(r *http.Request) (map[string]any, error) {
	var payload map[string]any
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&payload); err != nil {
		return nil, fmt.Errorf("failed to decode JSON body: %w", err)
	}
	return payload, nil
}

func writeJSON(w http.ResponseWriter, status int, data any) {
	encoded, err := json.Marshal(data)
	if err != nil {
		http.Error(w, `{"error":{"type":"internal_error","message":"failed to encode response"}}`, http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(encoded)
}

func writeAPIError(w http.ResponseWriter, status int, errType, msg string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]any{
			"type":    errType,
			"message": msg,
		},
	})
}
