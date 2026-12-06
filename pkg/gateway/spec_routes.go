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
	"io"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
)

const statusCancelled = "cancelled"

// BatchRecord represents a batch job (/v1/batches or /v1/messages/batches or /v1alpha/file-processors/jobs).
type BatchRecord struct {
	ID        string         `json:"id"`
	Object    string         `json:"object"`
	Status    string         `json:"status"`
	CreatedAt int64          `json:"created_at"`
	Endpoint  string         `json:"endpoint,omitempty"`
	InputFile string         `json:"input_file_id,omitempty"`
	Metadata  map[string]any `json:"metadata,omitempty"`
	Results   []any          `json:"-"`
}

// SkillRecord represents a versioned agent skill (/v1alpha/skills).
type SkillRecord struct {
	ID        string            `json:"id"`
	Name      string            `json:"name"`
	Version   string            `json:"version"`
	CreatedAt int64             `json:"created_at"`
	Content   string            `json:"-"`
	Versions  map[string]string `json:"-"`
}

// ConnectorRecord represents an admin-visible MCP/tool connector (/v1alpha/admin/connectors).
type ConnectorRecord struct {
	ConnectorID   string            `json:"connector_id"`
	ConnectorType string            `json:"connector_type"`
	URL           string            `json:"url"`
	Authorization string            `json:"-"`
	Headers       map[string]string `json:"-"`
	Tools         []map[string]any  `json:"tools,omitempty"`
}

type specStore struct {
	mu               sync.RWMutex
	completions      map[string]map[string]any
	completionMsgs   map[string][]any
	convItems        map[string][]map[string]any
	promptVersions   map[string][]PromptRecord
	batches          map[string]BatchRecord
	messageBatches   map[string]BatchRecord
	fileProcJobs     map[string]BatchRecord
	vsFileBatches    map[string]map[string]BatchRecord
	skills           map[string]*SkillRecord
	connectors       map[string]ConnectorRecord
	responseInputs   map[string][]any
}

func newSpecStore() *specStore {
	return &specStore{
		completions:    make(map[string]map[string]any),
		completionMsgs: make(map[string][]any),
		convItems:      make(map[string][]map[string]any),
		promptVersions: make(map[string][]PromptRecord),
		batches:        make(map[string]BatchRecord),
		messageBatches: make(map[string]BatchRecord),
		fileProcJobs:   make(map[string]BatchRecord),
		vsFileBatches:  make(map[string]map[string]BatchRecord),
		skills:         make(map[string]*SkillRecord),
		connectors:     make(map[string]ConnectorRecord),
		responseInputs: make(map[string][]any),
	}
}

func (s *Server) registerSpecRoutes() {
	s.registerStableSpecRoutes()
	s.registerExperimentalSpecRoutes()
}

func (s *Server) registerStableSpecRoutes() {
	// Inspect & completions storage
	s.mux.HandleFunc("GET /v1/inspect/routes", s.handleListRoutes)
	s.mux.HandleFunc("GET /v1/chat/completions", s.handleListChatCompletions)
	s.mux.HandleFunc("GET /v1/chat/completions/{completion_id}", s.handleGetChatCompletion)
	s.mux.HandleFunc("GET /v1/chat/completions/{completion_id}/messages", s.handleGetChatCompletionMessages)

	// Responses extras
	s.mux.HandleFunc("GET /v1/responses/{response_id}/input_items", s.handleResponseInputItems)
	s.mux.HandleFunc("POST /v1/responses/{response_id}/cancel", s.handleCancelResponse)
	s.mux.HandleFunc("POST /v1/responses/compact", s.handleCompactResponse)

	// Conversations items
	s.mux.HandleFunc("GET /v1/conversations/{conversation_id}/items", s.handleListConversationItems)
	s.mux.HandleFunc("POST /v1/conversations/{conversation_id}/items", s.handleCreateConversationItems)
	s.mux.HandleFunc("GET /v1/conversations/{conversation_id}/items/{item_id}", s.handleGetConversationItem)
	s.mux.HandleFunc("DELETE /v1/conversations/{conversation_id}/items/{item_id}", s.handleDeleteConversationItem)

	// Prompts PUT & version routes (per ogx-spec.yaml)
	s.mux.HandleFunc("PUT /v1/prompts/{prompt_id}", s.handleUpdatePrompt)
	s.mux.HandleFunc("PUT /v1/prompts/{prompt_id}/set-default-version", s.handleSetDefaultPromptVersion)
	s.mux.HandleFunc("GET /v1/prompts/{prompt_id}/versions", s.handleListPromptVersions)

	// Vector stores update, files, file_batches, and vector-io
	s.mux.HandleFunc("POST /v1/vector_stores/{vector_store_id}", s.handleUpdateVectorStore)
	s.mux.HandleFunc("GET /v1/vector_stores/{vector_store_id}/files", s.handleListVectorStoreFiles)
	s.mux.HandleFunc("POST /v1/vector_stores/{vector_store_id}/files", s.handleAttachVectorStoreFile)
	s.mux.HandleFunc("GET /v1/vector_stores/{vector_store_id}/files/{file_id}", s.handleGetVectorStoreFile)
	s.mux.HandleFunc("POST /v1/vector_stores/{vector_store_id}/files/{file_id}", s.handleGetVectorStoreFile)
	s.mux.HandleFunc("DELETE /v1/vector_stores/{vector_store_id}/files/{file_id}", s.handleDeleteVectorStoreFile)
	s.mux.HandleFunc("GET /v1/vector_stores/{vector_store_id}/files/{file_id}/content", s.handleGetFileContent)
	s.mux.HandleFunc("POST /v1/vector_stores/{vector_store_id}/file_batches", s.handleCreateVSFileBatch)
	s.mux.HandleFunc("GET /v1/vector_stores/{vector_store_id}/file_batches/{batch_id}", s.handleGetVSFileBatch)
	s.mux.HandleFunc("POST /v1/vector_stores/{vector_store_id}/file_batches/{batch_id}/cancel", s.handleCancelVSFileBatch)
	s.mux.HandleFunc("GET /v1/vector_stores/{vector_store_id}/file_batches/{batch_id}/files", s.handleListVectorStoreFiles)
	s.mux.HandleFunc("POST /v1/vector-io/insert", s.handleVectorIOInsert)
	s.mux.HandleFunc("POST /v1/vector-io/query", s.handleVectorIOQuery)

	// Batches & Anthropic message batches / count_tokens & systemone
	s.mux.HandleFunc("GET /v1/batches", s.handleListBatches)
	s.mux.HandleFunc("POST /v1/batches", s.handleCreateBatch)
	s.mux.HandleFunc("GET /v1/batches/{batch_id}", s.handleGetBatch)
	s.mux.HandleFunc("POST /v1/batches/{batch_id}/cancel", s.handleCancelBatch)
	s.mux.HandleFunc("POST /v1/messages/count_tokens", s.handleCountTokens)
	s.mux.HandleFunc("GET /v1/messages/batches", s.handleListMessageBatches)
	s.mux.HandleFunc("POST /v1/messages/batches", s.handleCreateMessageBatch)
	s.mux.HandleFunc("GET /v1/messages/batches/{message_batch_id}", s.handleGetMessageBatch)
	s.mux.HandleFunc("POST /v1/messages/batches/{message_batch_id}/cancel", s.handleCancelMessageBatch)
	s.mux.HandleFunc("GET /v1/messages/batches/{message_batch_id}/results", s.handleGetMessageBatchResults)
	s.mux.HandleFunc("POST /v1/systemone", s.handleSystemOne)
	s.mux.HandleFunc("POST /v1/tool-runtime/invoke", s.handleInvokeToolRuntime)
}

func (s *Server) registerExperimentalSpecRoutes() {
	s.bindRoutes([]routeBinding{
		// Admin aliases (/v1alpha/admin/*)
		{"GET /v1alpha/admin/health", s.handleHealth},
		{"GET /v1alpha/admin/version", s.handleVersion},
		{"GET /v1alpha/admin/providers", s.handleListProviders},
		{"GET /v1alpha/admin/providers/{provider_id}", s.handleGetProvider},
		{"GET /v1alpha/admin/inspect/routes", s.handleListRoutes},
		{"GET /v1alpha/admin/connectors", s.handleListConnectors},
		{"GET /v1alpha/admin/connectors/{connector_id}", s.handleGetConnector},
		{"GET /v1alpha/admin/connectors/{connector_id}/tools", s.handleListConnectorTools},
		{"GET /v1alpha/admin/connectors/{connector_id}/tools/{tool_name}", s.handleGetConnectorTool},
		// Experimental inference rerank & interactions
		{"POST /v1alpha/inference/rerank", s.handleRerank},
		{"POST /v1alpha/interactions", s.handleCreateResponse},
		// File processor jobs
		{"GET /v1alpha/file-processors/jobs", s.handleListFileProcJobs},
		{"POST /v1alpha/file-processors/jobs", s.handleCreateFileProcJob},
		{"GET /v1alpha/file-processors/jobs/{job_id}", s.handleGetFileProcJob},
		{"POST /v1alpha/file-processors/jobs/{job_id}/cancel", s.handleCancelFileProcJob},
		// Skills API (/v1alpha/skills)
		{"GET /v1alpha/skills", s.handleListSkills},
		{"POST /v1alpha/skills", s.handleCreateSkill},
		{"GET /v1alpha/skills/{skill_id}", s.handleGetSkill},
		{"POST /v1alpha/skills/{skill_id}", s.handleUpdateSkill},
		{"DELETE /v1alpha/skills/{skill_id}", s.handleDeleteSkill},
		{"GET /v1alpha/skills/{skill_id}/content", s.handleGetSkillContent},
		{"GET /v1alpha/skills/{skill_id}/versions", s.handleListSkillVersions},
		{"POST /v1alpha/skills/{skill_id}/versions", s.handleCreateSkillVersion},
		{"GET /v1alpha/skills/{skill_id}/versions/{version}", s.handleGetSkillVersion},
		{"DELETE /v1alpha/skills/{skill_id}/versions/{version}", s.handleDeleteSkillVersion},
		{"GET /v1alpha/skills/{skill_id}/versions/{version}/content", s.handleGetSkillVersionContent},
	})
}

func (s *Server) handleListChatCompletions(w http.ResponseWriter, _ *http.Request) {
	s.spec.mu.RLock()
	out := make([]map[string]any, 0, len(s.spec.completions))
	for _, c := range s.spec.completions {
		out = append(out, c)
	}
	s.spec.mu.RUnlock()
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": out})
}

func (s *Server) handleGetChatCompletion(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("completion_id")
	s.spec.mu.RLock()
	c, ok := s.spec.completions[id]
	s.spec.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("completion %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, c)
}

func (s *Server) handleGetChatCompletionMessages(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("completion_id")
	s.spec.mu.RLock()
	msgs, ok := s.spec.completionMsgs[id]
	s.spec.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("completion %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": msgs})
}

func (s *Server) handleResponseInputItems(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("response_id")
	if _, ok := s.store.GetResponse(id); !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("response %q not found", id))
		return
	}
	s.spec.mu.RLock()
	items := s.spec.responseInputs[id]
	s.spec.mu.RUnlock()
	if items == nil {
		items = []any{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": items})
}

func (s *Server) handleCancelResponse(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("response_id")
	resp, ok := s.store.GetResponse(id)
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("response %q not found", id))
		return
	}
	resp.Status = statusCancelled
	s.store.SaveResponse(resp)
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleCompactResponse(w http.ResponseWriter, r *http.Request) {
	payload, err := decodeJSONMap(r)
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id":         newObjectID("resp_cmp"),
		"object":     "response.compaction",
		"created_at": time.Now().Unix(),
		"output":     payload["input"],
	})
}

func (s *Server) handleCreateConversationItems(w http.ResponseWriter, r *http.Request) {
	convID := r.PathValue("conversation_id")
	var req struct {
		Items []map[string]any `json:"items"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode items: %v", err))
		return
	}
	created := make([]map[string]any, 0, len(req.Items))
	for _, item := range req.Items {
		if _, hasID := item["id"]; !hasID {
			item["id"] = newObjectID("item")
		}
		created = append(created, item)
	}
	s.spec.mu.Lock()
	s.spec.convItems[convID] = append(s.spec.convItems[convID], created...)
	s.spec.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": created})
}

func (s *Server) handleListConversationItems(w http.ResponseWriter, r *http.Request) {
	convID := r.PathValue("conversation_id")
	s.spec.mu.RLock()
	items := append([]map[string]any(nil), s.spec.convItems[convID]...)
	s.spec.mu.RUnlock()
	if items == nil {
		items = []map[string]any{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": items})
}

func (s *Server) handleGetConversationItem(w http.ResponseWriter, r *http.Request) {
	convID := r.PathValue("conversation_id")
	itemID := r.PathValue("item_id")
	s.spec.mu.RLock()
	defer s.spec.mu.RUnlock()
	for _, item := range s.spec.convItems[convID] {
		if id, _ := item["id"].(string); id == itemID {
			writeJSON(w, http.StatusOK, item)
			return
		}
	}
	writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("conversation item %q not found", itemID))
}

func (s *Server) handleDeleteConversationItem(w http.ResponseWriter, r *http.Request) {
	convID := r.PathValue("conversation_id")
	itemID := r.PathValue("item_id")
	s.spec.mu.Lock()
	defer s.spec.mu.Unlock()
	items := s.spec.convItems[convID]
	for i, item := range items {
		if id, _ := item["id"].(string); id == itemID {
			s.spec.convItems[convID] = append(items[:i], items[i+1:]...)
			writeJSON(w, http.StatusOK, map[string]any{"id": itemID, "object": "conversation.item.deleted", "deleted": true})
			return
		}
	}
	writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("conversation item %q not found", itemID))
}

func (s *Server) handleSetDefaultPromptVersion(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("prompt_id")
	var req struct {
		Version int64 `json:"version"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode version: %v", err))
		return
	}
	s.ext.mu.Lock()
	defer s.ext.mu.Unlock()
	rec, ok := s.ext.prompts[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("prompt %q not found", id))
		return
	}
	if req.Version > 0 {
		rec.Version = req.Version
	}
	rec.IsDefault = true
	s.ext.prompts[id] = rec
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleListPromptVersions(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("prompt_id")
	s.ext.mu.RLock()
	rec, ok := s.ext.prompts[id]
	s.ext.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("prompt %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"data": []PromptRecord{rec}})
}

func (s *Server) handleUpdateVectorStore(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("vector_store_id")
	var req struct {
		Name     string            `json:"name"`
		Metadata map[string]string `json:"metadata"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode vector store update: %v", err))
		return
	}
	s.store.mu.Lock()
	defer s.store.mu.Unlock()
	rec, ok := s.store.vectorStores[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("vector store %q not found", id))
		return
	}
	if req.Name != "" {
		rec.Name = req.Name
	}
	if req.Metadata != nil {
		rec.Metadata = req.Metadata
	}
	writeJSON(w, http.StatusOK, *rec)
}

func (s *Server) handleListVectorStoreFiles(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("vector_store_id")
	rec, ok := s.store.GetVectorStore(id)
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("vector store %q not found", id))
		return
	}
	data := make([]map[string]any, 0, len(rec.Documents))
	for _, doc := range rec.Documents {
		data = append(data, map[string]any{
			"id":              doc.ID,
			"object":          "vector_store.file",
			"vector_store_id": id,
			"status":          "completed",
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
}

func (s *Server) handleAttachVectorStoreFile(w http.ResponseWriter, r *http.Request) {
	vsID := r.PathValue("vector_store_id")
	var req struct {
		FileID string `json:"file_id"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode file attach: %v", err))
		return
	}
	s.store.mu.Lock()
	defer s.store.mu.Unlock()
	rec, ok := s.store.vectorStores[vsID]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("vector store %q not found", vsID))
		return
	}
	f, ok := s.store.files[req.FileID]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("file %q not found", req.FileID))
		return
	}
	rec.Documents = append(rec.Documents, VectorDocument{ID: f.ID, Filename: f.Filename, Text: string(f.Content)})
	writeJSON(w, http.StatusOK, map[string]any{
		"id":              f.ID,
		"object":          "vector_store.file",
		"vector_store_id": vsID,
		"status":          "completed",
	})
}

func (s *Server) handleGetVectorStoreFile(w http.ResponseWriter, r *http.Request) {
	vsID := r.PathValue("vector_store_id")
	fileID := r.PathValue("file_id")
	rec, ok := s.store.GetVectorStore(vsID)
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("vector store %q not found", vsID))
		return
	}
	for _, doc := range rec.Documents {
		if doc.ID == fileID {
			writeJSON(w, http.StatusOK, map[string]any{
				"id":              doc.ID,
				"object":          "vector_store.file",
				"vector_store_id": vsID,
				"status":          "completed",
			})
			return
		}
	}
	writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("file %q not found in vector store %q", fileID, vsID))
}

func (s *Server) handleDeleteVectorStoreFile(w http.ResponseWriter, r *http.Request) {
	vsID := r.PathValue("vector_store_id")
	fileID := r.PathValue("file_id")
	s.store.mu.Lock()
	defer s.store.mu.Unlock()
	rec, ok := s.store.vectorStores[vsID]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("vector store %q not found", vsID))
		return
	}
	for i, doc := range rec.Documents {
		if doc.ID == fileID {
			rec.Documents = append(rec.Documents[:i], rec.Documents[i+1:]...)
			writeJSON(w, http.StatusOK, map[string]any{"id": fileID, "object": "vector_store.file.deleted", "deleted": true})
			return
		}
	}
	writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("file %q not found", fileID))
}

func (s *Server) handleCreateVSFileBatch(w http.ResponseWriter, r *http.Request) {
	vsID := r.PathValue("vector_store_id")
	var req struct {
		FileIDs []string `json:"file_ids"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode file batch: %v", err))
		return
	}
	s.store.mu.Lock()
	rec, ok := s.store.vectorStores[vsID]
	if ok {
		for _, fid := range req.FileIDs {
			if f, exists := s.store.files[fid]; exists {
				rec.Documents = append(rec.Documents, VectorDocument{ID: f.ID, Filename: f.Filename, Text: string(f.Content)})
			}
		}
	}
	s.store.mu.Unlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("vector store %q not found", vsID))
		return
	}
	batch := BatchRecord{ID: newObjectID("vsfb"), Object: "vector_store.files_batch", Status: "completed", CreatedAt: time.Now().Unix()}
	s.spec.mu.Lock()
	if s.spec.vsFileBatches[vsID] == nil {
		s.spec.vsFileBatches[vsID] = make(map[string]BatchRecord)
	}
	s.spec.vsFileBatches[vsID][batch.ID] = batch
	s.spec.mu.Unlock()
	writeJSON(w, http.StatusOK, batch)
}

func (s *Server) handleGetVSFileBatch(w http.ResponseWriter, r *http.Request) {
	vsID, batchID := r.PathValue("vector_store_id"), r.PathValue("batch_id")
	s.spec.mu.RLock()
	batch, ok := s.spec.vsFileBatches[vsID][batchID]
	s.spec.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("file batch %q not found", batchID))
		return
	}
	writeJSON(w, http.StatusOK, batch)
}

func (s *Server) handleCancelVSFileBatch(w http.ResponseWriter, r *http.Request) {
	vsID, batchID := r.PathValue("vector_store_id"), r.PathValue("batch_id")
	s.spec.mu.Lock()
	defer s.spec.mu.Unlock()
	batch, ok := s.spec.vsFileBatches[vsID][batchID]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("file batch %q not found", batchID))
		return
	}
	batch.Status = statusCancelled
	s.spec.vsFileBatches[vsID][batchID] = batch
	writeJSON(w, http.StatusOK, batch)
}

func (s *Server) handleVectorIOInsert(w http.ResponseWriter, r *http.Request) {
	var req struct {
		VectorStoreID string `json:"vector_store_id"`
		Chunks        []struct {
			ChunkID string `json:"chunk_id"`
			Content string `json:"content"`
		} `json:"chunks"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode vector-io insert: %v", err))
		return
	}
	s.store.mu.Lock()
	rec, ok := s.store.vectorStores[req.VectorStoreID]
	if !ok {
		rec = &VectorStoreRecord{ID: req.VectorStoreID, Object: "vector_store", Name: req.VectorStoreID, CreatedAt: time.Now().Unix(), Status: "completed"}
		s.store.vectorStores[req.VectorStoreID] = rec
	}
	for _, ch := range req.Chunks {
		id := ch.ChunkID
		if id == "" {
			id = newObjectID("chunk")
		}
		rec.Documents = append(rec.Documents, VectorDocument{ID: id, Text: ch.Content})
	}
	s.store.mu.Unlock()
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) handleVectorIOQuery(w http.ResponseWriter, r *http.Request) {
	var req struct {
		VectorStoreID string         `json:"vector_store_id"`
		Query         string         `json:"query"`
		Params        map[string]any `json:"params"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode vector-io query: %v", err))
		return
	}
	results, ok := s.store.SearchVectorStore(req.VectorStoreID, req.Query, 0)
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("vector store %q not found", req.VectorStoreID))
		return
	}
	chunks := make([]map[string]any, 0, len(results))
	scores := make([]float64, 0, len(results))
	for _, res := range results {
		text := ""
		if len(res.Content) > 0 {
			text = res.Content[0].Text
		}
		chunks = append(chunks, map[string]any{"chunk_id": res.FileID, "content": text})
		scores = append(scores, res.Score)
	}
	writeJSON(w, http.StatusOK, map[string]any{"chunks": chunks, "scores": scores})
}

func (s *Server) handleCreateBatch(w http.ResponseWriter, r *http.Request) {
	s.createGenericBatch(w, r, "batch", "batch", s.spec.batches)
}

func (s *Server) handleListBatches(w http.ResponseWriter, _ *http.Request) {
	s.listGenericBatches(w, s.spec.batches)
}

func (s *Server) handleGetBatch(w http.ResponseWriter, r *http.Request) {
	s.getGenericBatch(w, r.PathValue("batch_id"), s.spec.batches)
}

func (s *Server) handleCancelBatch(w http.ResponseWriter, r *http.Request) {
	s.cancelGenericBatch(w, r.PathValue("batch_id"), s.spec.batches)
}

func (s *Server) handleCreateMessageBatch(w http.ResponseWriter, r *http.Request) {
	s.createGenericBatch(w, r, "msgbatch", "message_batch", s.spec.messageBatches)
}

func (s *Server) handleListMessageBatches(w http.ResponseWriter, _ *http.Request) {
	s.listGenericBatches(w, s.spec.messageBatches)
}

func (s *Server) handleGetMessageBatch(w http.ResponseWriter, r *http.Request) {
	s.getGenericBatch(w, r.PathValue("message_batch_id"), s.spec.messageBatches)
}

func (s *Server) handleCancelMessageBatch(w http.ResponseWriter, r *http.Request) {
	s.cancelGenericBatch(w, r.PathValue("message_batch_id"), s.spec.messageBatches)
}

func (s *Server) handleGetMessageBatchResults(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("message_batch_id")
	s.spec.mu.RLock()
	_, ok := s.spec.messageBatches[id]
	s.spec.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("message batch %q not found", id))
		return
	}
	w.Header().Set("Content-Type", "application/x-jsonl")
	w.WriteHeader(http.StatusOK)
}

func (s *Server) handleCreateFileProcJob(w http.ResponseWriter, r *http.Request) {
	s.createGenericBatch(w, r, "fpjob", "file_processor.job", s.spec.fileProcJobs)
}

func (s *Server) handleListFileProcJobs(w http.ResponseWriter, _ *http.Request) {
	s.listGenericBatches(w, s.spec.fileProcJobs)
}

func (s *Server) handleGetFileProcJob(w http.ResponseWriter, r *http.Request) {
	s.getGenericBatch(w, r.PathValue("job_id"), s.spec.fileProcJobs)
}

func (s *Server) handleCancelFileProcJob(w http.ResponseWriter, r *http.Request) {
	s.cancelGenericBatch(w, r.PathValue("job_id"), s.spec.fileProcJobs)
}

func (s *Server) createGenericBatch(w http.ResponseWriter, r *http.Request, prefix, object string, target map[string]BatchRecord) {
	var req struct {
		Endpoint  string         `json:"endpoint"`
		InputFile string         `json:"input_file_id"`
		Metadata  map[string]any `json:"metadata"`
	}
	if r.Body != nil {
		_ = json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req)
	}
	rec := BatchRecord{
		ID:        newObjectID(prefix),
		Object:    object,
		Status:    "in_progress",
		CreatedAt: time.Now().Unix(),
		Endpoint:  req.Endpoint,
		InputFile: req.InputFile,
		Metadata:  req.Metadata,
	}
	s.spec.mu.Lock()
	target[rec.ID] = rec
	s.spec.mu.Unlock()
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) listGenericBatches(w http.ResponseWriter, target map[string]BatchRecord) {
	s.spec.mu.RLock()
	out := make([]BatchRecord, 0, len(target))
	for _, b := range target {
		out = append(out, b)
	}
	s.spec.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].CreatedAt > out[j].CreatedAt })
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": out})
}

func (s *Server) getGenericBatch(w http.ResponseWriter, id string, target map[string]BatchRecord) {
	s.spec.mu.RLock()
	rec, ok := target[id]
	s.spec.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("job %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) cancelGenericBatch(w http.ResponseWriter, id string, target map[string]BatchRecord) {
	s.spec.mu.Lock()
	defer s.spec.mu.Unlock()
	rec, ok := target[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("job %q not found", id))
		return
	}
	rec.Status = statusCancelled
	target[id] = rec
	writeJSON(w, http.StatusOK, rec)
}

func (s *Server) handleCountTokens(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(io.LimitReader(r.Body, maxRequestBodyBytes))
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", "failed to read body")
		return
	}
	// Approximate 1 token per 4 chars for local token counting
	const charsPerToken = 4
	tokens := max(1, len(strings.TrimSpace(string(body)))/charsPerToken)
	writeJSON(w, http.StatusOK, map[string]int{"input_tokens": tokens})
}

func (s *Server) handleSystemOne(w http.ResponseWriter, r *http.Request) {
	s.handleCreateResponse(w, r)
}

func (s *Server) handleRerank(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Model string   `json:"model"`
		Query string   `json:"query"`
		Items []string `json:"items"`
		TopK  int      `json:"top_k"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode rerank request: %v", err))
		return
	}
	terms := tokenize(req.Query)
	type scored struct {
		Index          int     `json:"index"`
		RelevanceScore float64 `json:"relevance_score"`
	}
	out := make([]scored, 0, len(req.Items))
	for i, item := range req.Items {
		out = append(out, scored{Index: i, RelevanceScore: lexicalScore(terms, item)})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].RelevanceScore > out[j].RelevanceScore })
	if req.TopK > 0 && req.TopK < len(out) {
		out = out[:req.TopK]
	}
	writeJSON(w, http.StatusOK, map[string]any{"data": out})
}

func (s *Server) handleListConnectors(w http.ResponseWriter, _ *http.Request) {
	s.spec.mu.RLock()
	out := make([]ConnectorRecord, 0, len(s.spec.connectors))
	for _, c := range s.spec.connectors {
		out = append(out, c)
	}
	s.spec.mu.RUnlock()
	writeJSON(w, http.StatusOK, map[string]any{"data": out})
}

func (s *Server) handleGetConnector(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("connector_id")
	s.spec.mu.RLock()
	c, ok := s.spec.connectors[id]
	s.spec.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("connector %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, c)
}

func (s *Server) handleListConnectorTools(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("connector_id")
	tools, status, err := s.resolveConnectorTools(r, id)
	if err != nil {
		writeAPIError(w, status, "upstream_error", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"data": tools})
}

func (s *Server) handleGetConnectorTool(w http.ResponseWriter, r *http.Request) {
	id, toolName := r.PathValue("connector_id"), r.PathValue("tool_name")
	tools, status, err := s.resolveConnectorTools(r, id)
	if err != nil {
		writeAPIError(w, status, "upstream_error", err.Error())
		return
	}
	for _, tool := range tools {
		if name, _ := tool["name"].(string); name == toolName {
			writeJSON(w, http.StatusOK, tool)
			return
		}
	}
	writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("tool %q not found", toolName))
}

func (s *Server) resolveConnectorTools(r *http.Request, id string) ([]map[string]any, int, error) {
	s.spec.mu.RLock()
	c, ok := s.spec.connectors[id]
	s.spec.mu.RUnlock()
	if !ok {
		return nil, http.StatusNotFound, fmt.Errorf("failed to find connector %q", id)
	}
	refresh := strings.EqualFold(r.URL.Query().Get("refresh"), "true")
	if len(c.Tools) > 0 && !refresh {
		return c.Tools, http.StatusOK, nil
	}
	if c.URL == "" {
		return []map[string]any{}, http.StatusOK, nil
	}
	discovered, err := NewMCPClient(c.URL, c.Authorization, c.Headers, s.router.httpClient).ListTools(r.Context())
	if err != nil {
		return nil, http.StatusBadGateway, err
	}
	tools := make([]map[string]any, 0, len(discovered))
	for _, t := range discovered {
		tools = append(tools, map[string]any{
			"name":         t.Name,
			"description":  t.Description,
			"input_schema": t.InputSchema,
		})
	}
	s.spec.mu.Lock()
	c.Tools = tools
	s.spec.connectors[id] = c
	s.spec.mu.Unlock()
	return tools, http.StatusOK, nil
}

func (s *Server) handleListSkills(w http.ResponseWriter, _ *http.Request) {
	s.spec.mu.RLock()
	out := make([]SkillRecord, 0, len(s.spec.skills))
	for _, sk := range s.spec.skills {
		out = append(out, *sk)
	}
	s.spec.mu.RUnlock()
	writeJSON(w, http.StatusOK, map[string]any{"data": out})
}

func (s *Server) handleCreateSkill(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Name    string `json:"name"`
		Content string `json:"content"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode skill: %v", err))
		return
	}
	rec := &SkillRecord{
		ID:        newObjectID("skill"),
		Name:      req.Name,
		Version:   "v1",
		CreatedAt: time.Now().Unix(),
		Content:   req.Content,
		Versions:  map[string]string{"v1": req.Content},
	}
	s.spec.mu.Lock()
	s.spec.skills[rec.ID] = rec
	s.spec.mu.Unlock()
	writeJSON(w, http.StatusOK, *rec)
}

func (s *Server) handleGetSkill(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("skill_id")
	s.spec.mu.RLock()
	sk, ok := s.spec.skills[id]
	s.spec.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, *sk)
}

func (s *Server) handleUpdateSkill(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("skill_id")
	var req struct {
		Name    string `json:"name"`
		Content string `json:"content"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode skill update: %v", err))
		return
	}
	s.spec.mu.Lock()
	defer s.spec.mu.Unlock()
	sk, ok := s.spec.skills[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill %q not found", id))
		return
	}
	if req.Name != "" {
		sk.Name = req.Name
	}
	if req.Content != "" {
		sk.Content = req.Content
	}
	writeJSON(w, http.StatusOK, *sk)
}

func (s *Server) handleDeleteSkill(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("skill_id")
	s.spec.mu.Lock()
	_, ok := s.spec.skills[id]
	if ok {
		delete(s.spec.skills, id)
	}
	s.spec.mu.Unlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill %q not found", id))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"id": id, "deleted": true})
}

func (s *Server) handleGetSkillContent(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("skill_id")
	s.spec.mu.RLock()
	sk, ok := s.spec.skills[id]
	s.spec.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill %q not found", id))
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, sk.Content)
}

func (s *Server) handleListSkillVersions(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("skill_id")
	s.spec.mu.RLock()
	sk, ok := s.spec.skills[id]
	var versions []string
	if ok {
		for v := range sk.Versions {
			versions = append(versions, v)
		}
	}
	s.spec.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill %q not found", id))
		return
	}
	sort.Strings(versions)
	writeJSON(w, http.StatusOK, map[string]any{"data": versions})
}

func (s *Server) handleCreateSkillVersion(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("skill_id")
	var req struct {
		Version string `json:"version"`
		Content string `json:"content"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode skill version: %v", err))
		return
	}
	s.spec.mu.Lock()
	defer s.spec.mu.Unlock()
	sk, ok := s.spec.skills[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill %q not found", id))
		return
	}
	ver := req.Version
	if ver == "" {
		ver = fmt.Sprintf("v%d", len(sk.Versions)+1)
	}
	sk.Versions[ver] = req.Content
	sk.Version = ver
	sk.Content = req.Content
	writeJSON(w, http.StatusOK, map[string]any{"skill_id": id, "version": ver})
}

func (s *Server) handleGetSkillVersion(w http.ResponseWriter, r *http.Request) {
	id, ver := r.PathValue("skill_id"), r.PathValue("version")
	s.spec.mu.RLock()
	defer s.spec.mu.RUnlock()
	sk, ok := s.spec.skills[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill %q not found", id))
		return
	}
	if _, exists := sk.Versions[ver]; !exists {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill version %q not found", ver))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"skill_id": id, "version": ver})
}

func (s *Server) handleDeleteSkillVersion(w http.ResponseWriter, r *http.Request) {
	id, ver := r.PathValue("skill_id"), r.PathValue("version")
	s.spec.mu.Lock()
	defer s.spec.mu.Unlock()
	sk, ok := s.spec.skills[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill %q not found", id))
		return
	}
	if _, exists := sk.Versions[ver]; !exists {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill version %q not found", ver))
		return
	}
	delete(sk.Versions, ver)
	writeJSON(w, http.StatusOK, map[string]any{"skill_id": id, "version": ver, "deleted": true})
}

func (s *Server) handleGetSkillVersionContent(w http.ResponseWriter, r *http.Request) {
	id, ver := r.PathValue("skill_id"), r.PathValue("version")
	s.spec.mu.RLock()
	defer s.spec.mu.RUnlock()
	sk, ok := s.spec.skills[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill %q not found", id))
		return
	}
	content, exists := sk.Versions[ver]
	if !exists {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("skill version %q not found", ver))
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, content)
}
