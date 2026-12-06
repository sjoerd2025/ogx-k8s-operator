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
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
)

// ConversationRecord represents an OpenAI/OGX conversation object (/v1/conversations).
type ConversationRecord struct {
	ID        string            `json:"id"`
	Object    string            `json:"object"`
	CreatedAt int64             `json:"created_at"`
	Metadata  map[string]string `json:"metadata,omitempty"`
}

// PromptRecord represents a versioned prompt object (/v1/prompts).
type PromptRecord struct {
	PromptID  string   `json:"prompt_id"`
	Prompt    string   `json:"prompt"`
	Version   int64    `json:"version"`
	Variables []string `json:"variables,omitempty"`
	IsDefault bool     `json:"is_default"`
}

// DatasetRecord represents a beta dataset registration (/v1beta/datasets).
type DatasetRecord struct {
	Identifier     string           `json:"identifier"`
	ProviderID     string           `json:"provider_id"`
	Purpose        string           `json:"purpose"`
	Source         map[string]any   `json:"source"`
	Metadata       map[string]any   `json:"metadata"`
	Type           string           `json:"type"`
	ProviderResID  string           `json:"provider_resource_id"`
	Rows           []map[string]any `json:"-"`
}

// BenchmarkRecord represents an alpha eval benchmark registration (/v1alpha/eval/benchmarks).
type BenchmarkRecord struct {
	Identifier       string         `json:"identifier"`
	DatasetID        string         `json:"dataset_id"`
	ScoringFunctions []string       `json:"scoring_functions"`
	ProviderID       string         `json:"provider_id"`
	ProviderResID    string         `json:"provider_resource_id"`
	Metadata         map[string]any `json:"metadata"`
	Type             string         `json:"type"`
}

type extendedStore struct {
	mu            sync.RWMutex
	conversations map[string]ConversationRecord
	prompts       map[string]PromptRecord
	datasets      map[string]*DatasetRecord
	benchmarks    map[string]BenchmarkRecord
}

func newExtendedStore() *extendedStore {
	return &extendedStore{
		conversations: make(map[string]ConversationRecord),
		prompts:       make(map[string]PromptRecord),
		datasets:      make(map[string]*DatasetRecord),
		benchmarks:    make(map[string]BenchmarkRecord),
	}
}

func (s *Server) registerExtendedRoutes() {
	// Conversations (/v1/conversations)
	s.mux.HandleFunc("POST /v1/conversations", s.handleCreateConversation)
	s.mux.HandleFunc("GET /v1/conversations/{conversation_id}", s.handleGetConversation)
	s.mux.HandleFunc("POST /v1/conversations/{conversation_id}", s.handleUpdateConversation)
	s.mux.HandleFunc("DELETE /v1/conversations/{conversation_id}", s.handleDeleteConversation)

	// Prompts (/v1/prompts)
	s.mux.HandleFunc("POST /v1/prompts", s.handleCreatePrompt)
	s.mux.HandleFunc("GET /v1/prompts", s.handleListPrompts)
	s.mux.HandleFunc("GET /v1/prompts/{prompt_id}", s.handleGetPrompt)
	s.mux.HandleFunc("POST /v1/prompts/{prompt_id}", s.handleUpdatePrompt)
	s.mux.HandleFunc("DELETE /v1/prompts/{prompt_id}", s.handleDeletePrompt)

	// Beta Datasets (/v1beta/datasets & /v1beta/datasetio)
	s.mux.HandleFunc("POST /v1beta/datasets", s.handleRegisterDataset)
	s.mux.HandleFunc("GET /v1beta/datasets", s.handleListDatasets)
	s.mux.HandleFunc("GET /v1beta/datasets/{dataset_id}", s.handleGetDataset)
	s.mux.HandleFunc("DELETE /v1beta/datasets/{dataset_id}", s.handleDeleteDataset)
	s.mux.HandleFunc("POST /v1beta/datasetio/append-rows/{dataset_id}", s.handleAppendDatasetRows)
	s.mux.HandleFunc("GET /v1beta/datasetio/iterrows/{dataset_id}", s.handleIterDatasetRows)

	// Alpha Eval Benchmarks (/v1alpha/eval/benchmarks)
	s.mux.HandleFunc("POST /v1alpha/eval/benchmarks", s.handleRegisterBenchmark)
	s.mux.HandleFunc("GET /v1alpha/eval/benchmarks", s.handleListBenchmarks)
	s.mux.HandleFunc("GET /v1alpha/eval/benchmarks/{benchmark_id}", s.handleGetBenchmark)

	// Generic /v1alpha/* upstream passthrough for eval jobs, post-training, alpha inference
	s.mux.HandleFunc("/v1alpha/{rest...}", s.handleAlphaPassthrough)
}

func (s *Server) handleCreateConversation(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Metadata map[string]string `json:"metadata"`
	}
	if r.Body != nil {
		_ = json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req)
	}
	rec := ConversationRecord{
		ID:        newObjectID("conv"),
		Object:    "conversation",
		CreatedAt: time.Now().Unix(),
		Metadata:  req.Metadata,
	}
	s.ext.mu.Lock()
	s.ext.conversations[rec.ID] = rec
	s.ext.mu.Unlock()
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleGetConversation(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("conversation_id")
	s.ext.mu.RLock()
	rec, ok := s.ext.conversations[id]
	s.ext.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("conversation %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleUpdateConversation(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("conversation_id")
	var req struct {
		Metadata map[string]string `json:"metadata"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode conversation update: %v", err))
		return
	}
	s.ext.mu.Lock()
	defer s.ext.mu.Unlock()
	rec, ok := s.ext.conversations[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("conversation %q not found", id))
		return
	}
	rec.Metadata = req.Metadata
	s.ext.conversations[id] = rec
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleDeleteConversation(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("conversation_id")
	s.ext.mu.Lock()
	_, ok := s.ext.conversations[id]
	if ok {
		delete(s.ext.conversations, id)
	}
	s.ext.mu.Unlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("conversation %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"id": id, "object": "conversation.deleted", "deleted": true})
}

func (s *Server) handleCreatePrompt(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Prompt    string   `json:"prompt"`
		Variables []string `json:"variables"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode prompt: %v", err))
		return
	}
	rec := PromptRecord{
		PromptID:  newObjectID("pmpt"),
		Prompt:    req.Prompt,
		Version:   1,
		Variables: req.Variables,
		IsDefault: true,
	}
	s.ext.mu.Lock()
	s.ext.prompts[rec.PromptID] = rec
	s.ext.mu.Unlock()
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleListPrompts(w http.ResponseWriter, _ *http.Request) {
	s.ext.mu.RLock()
	out := make([]PromptRecord, 0, len(s.ext.prompts))
	for _, p := range s.ext.prompts {
		out = append(out, p)
	}
	s.ext.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].PromptID < out[j].PromptID })
	writeJSON(w, http.StatusOK, map[string]any{"data": out})
}

func (s *Server) handleGetPrompt(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("prompt_id")
	s.ext.mu.RLock()
	rec, ok := s.ext.prompts[id]
	s.ext.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("prompt %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleUpdatePrompt(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("prompt_id")
	var req struct {
		Prompt    string   `json:"prompt"`
		Variables []string `json:"variables"`
		Version   int64    `json:"version"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode prompt update: %v", err))
		return
	}
	s.ext.mu.Lock()
	defer s.ext.mu.Unlock()
	rec, ok := s.ext.prompts[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("prompt %q not found", id))
		return
	}
	rec.Prompt = req.Prompt
	rec.Variables = req.Variables
	rec.Version++
	s.ext.prompts[id] = rec
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleDeletePrompt(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("prompt_id")
	s.ext.mu.Lock()
	_, ok := s.ext.prompts[id]
	if ok {
		delete(s.ext.prompts, id)
	}
	s.ext.mu.Unlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("prompt %q not found", id))
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) handleRegisterDataset(w http.ResponseWriter, r *http.Request) {
	var req struct {
		DatasetID string         `json:"dataset_id"`
		Purpose   string         `json:"purpose"`
		Source    map[string]any `json:"source"`
		Metadata  map[string]any `json:"metadata"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode dataset: %v", err))
		return
	}
	id := req.DatasetID
	if id == "" {
		id = newObjectID("ds")
	}
	if req.Metadata == nil {
		req.Metadata = map[string]any{}
	}
	rec := &DatasetRecord{
		Identifier:    id,
		ProviderID:    "inline::gateway",
		ProviderResID: id,
		Purpose:       req.Purpose,
		Source:        req.Source,
		Metadata:      req.Metadata,
		Type:          "dataset",
	}
	s.ext.mu.Lock()
	s.ext.datasets[id] = rec
	s.ext.mu.Unlock()
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleListDatasets(w http.ResponseWriter, _ *http.Request) {
	s.ext.mu.RLock()
	out := make([]DatasetRecord, 0, len(s.ext.datasets))
	for _, d := range s.ext.datasets {
		out = append(out, *d)
	}
	s.ext.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].Identifier < out[j].Identifier })
	writeJSON(w, http.StatusOK, map[string]any{"data": out})
}

func (s *Server) handleGetDataset(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("dataset_id")
	s.ext.mu.RLock()
	rec, ok := s.ext.datasets[id]
	s.ext.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("dataset %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleDeleteDataset(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("dataset_id")
	s.ext.mu.Lock()
	_, ok := s.ext.datasets[id]
	if ok {
		delete(s.ext.datasets, id)
	}
	s.ext.mu.Unlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("dataset %q not found", id))
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) handleAppendDatasetRows(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("dataset_id")
	var req struct {
		Rows []map[string]any `json:"rows"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode dataset rows: %v", err))
		return
	}
	s.ext.mu.Lock()
	rec, ok := s.ext.datasets[id]
	if ok {
		rec.Rows = append(rec.Rows, req.Rows...)
	}
	s.ext.mu.Unlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("dataset %q not found", id))
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) handleIterDatasetRows(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("dataset_id")
	s.ext.mu.RLock()
	rec, ok := s.ext.datasets[id]
	var rows []map[string]any
	if ok {
		rows = append([]map[string]any(nil), rec.Rows...)
	}
	s.ext.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("dataset %q not found", id))
		return
	}
	if rows == nil {
		rows = []map[string]any{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"data": rows, "has_more": false})
}

func (s *Server) handleRegisterBenchmark(w http.ResponseWriter, r *http.Request) {
	var req struct {
		BenchmarkID      string         `json:"benchmark_id"`
		DatasetID        string         `json:"dataset_id"`
		ScoringFunctions []string       `json:"scoring_functions"`
		Metadata         map[string]any `json:"metadata"`
		ProviderID       string         `json:"provider_id"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode benchmark: %v", err))
		return
	}
	if req.BenchmarkID == "" {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "benchmark_id is required")
		return
	}
	providerID := req.ProviderID
	if providerID == "" {
		providerID = "inline::gateway"
	}
	if req.Metadata == nil {
		req.Metadata = map[string]any{}
	}
	rec := BenchmarkRecord{
		Identifier:       req.BenchmarkID,
		DatasetID:        req.DatasetID,
		ScoringFunctions: req.ScoringFunctions,
		ProviderID:       providerID,
		ProviderResID:    req.BenchmarkID,
		Metadata:         req.Metadata,
		Type:             "benchmark",
	}
	s.ext.mu.Lock()
	s.ext.benchmarks[rec.Identifier] = rec
	s.ext.mu.Unlock()
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleListBenchmarks(w http.ResponseWriter, _ *http.Request) {
	s.ext.mu.RLock()
	out := make([]BenchmarkRecord, 0, len(s.ext.benchmarks))
	for _, b := range s.ext.benchmarks {
		out = append(out, b)
	}
	s.ext.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].Identifier < out[j].Identifier })
	writeJSON(w, http.StatusOK, map[string]any{"data": out})
}

func (s *Server) handleGetBenchmark(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("benchmark_id")
	s.ext.mu.RLock()
	rec, ok := s.ext.benchmarks[id]
	s.ext.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("benchmark %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, rec)
}

// handleAlphaPassthrough forwards /v1alpha/* requests (eval jobs, post-training,
// alpha inference) to the first healthy configured backend provider.
func (s *Server) handleAlphaPassthrough(w http.ResponseWriter, r *http.Request) {
	candidates, _ := s.router.ResolveCandidates("")
	if len(candidates) == 0 {
		writeAPIError(w, http.StatusBadGateway, "upstream_error", "no upstream provider configured for /v1alpha passthrough")
		return
	}
	bodyBytes, err := io.ReadAll(io.LimitReader(r.Body, maxRequestBodyBytes))
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "failed to read request body")
		return
	}
	provider := candidates[0]
	targetURL := strings.TrimRight(provider.BaseURL, "/") + r.URL.Path
	if r.URL.RawQuery != "" {
		targetURL += "?" + r.URL.RawQuery
	}
	upReq, err := http.NewRequestWithContext(r.Context(), r.Method, targetURL, bytes.NewReader(bodyBytes))
	if err != nil {
		writeAPIError(w, http.StatusBadGateway, "upstream_error", fmt.Sprintf("failed to build passthrough request: %v", err))
		return
	}
	applyProviderRequestHeaders(upReq, provider)
	status, respBody, err := s.router.doAndReadBody(upReq)
	if err != nil {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusBadGateway, "upstream_error", err.Error())
		return
	}
	w.Header().Set("X-Ogx-Provider", provider.ProviderID)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(respBody)
}
