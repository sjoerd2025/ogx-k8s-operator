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
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"
)

// StoredResponse represents an OpenAI/OGX Responses API object.
type StoredResponse struct {
	ID         string           `json:"id"`
	Object     string           `json:"object"`
	CreatedAt  int64            `json:"created_at"`
	Status     string           `json:"status"`
	Model      string           `json:"model"`
	Output     []ResponseOutput `json:"output"`
	OutputText string           `json:"output_text,omitempty"`
	Usage      map[string]any   `json:"usage,omitempty"`
}

// ResponseOutput represents one output message item in a Responses API payload.
type ResponseOutput struct {
	ID      string            `json:"id"`
	Type    string            `json:"type"`
	Role    string            `json:"role"`
	Status  string            `json:"status"`
	Content []ResponseContent `json:"content"`
}

// ResponseContent represents an output text chunk in a Responses API item.
type ResponseContent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// StoredFile represents an uploaded file for /v1/files.
type StoredFile struct {
	ID        string `json:"id"`
	Object    string `json:"object"`
	Bytes     int    `json:"bytes"`
	CreatedAt int64  `json:"created_at"`
	Filename  string `json:"filename"`
	Purpose   string `json:"purpose"`
	Content   []byte `json:"-"`
}

// VectorStoreRecord represents a managed vector store for /v1/vector_stores.
type VectorStoreRecord struct {
	ID        string            `json:"id"`
	Object    string            `json:"object"`
	Name      string            `json:"name"`
	CreatedAt int64             `json:"created_at"`
	Status    string            `json:"status"`
	Metadata  map[string]string `json:"metadata,omitempty"`
	Documents []VectorDocument  `json:"-"`
}

// VectorDocument stores a searchable document chunk inside a VectorStoreRecord.
type VectorDocument struct {
	ID       string            `json:"id"`
	Filename string            `json:"filename,omitempty"`
	Text     string            `json:"text"`
	Metadata map[string]string `json:"metadata,omitempty"`
}

// VectorSearchResult represents one match returned by POST /v1/vector_stores/{id}/search.
type VectorSearchResult struct {
	FileID   string            `json:"file_id"`
	Filename string            `json:"filename,omitempty"`
	Score    float64           `json:"score"`
	Content  []ResponseContent `json:"content"`
}

// Store provides thread-safe in-memory persistence for Responses, Files, and Vector Stores.
type Store struct {
	mu           sync.RWMutex
	responses    map[string]StoredResponse
	files        map[string]StoredFile
	vectorStores map[string]*VectorStoreRecord
}

// NewStore creates an initialized in-memory gateway Store.
func NewStore() *Store {
	return &Store{
		responses:    make(map[string]StoredResponse),
		files:        make(map[string]StoredFile),
		vectorStores: make(map[string]*VectorStoreRecord),
	}
}

// SaveResponse stores a response object.
func (s *Store) SaveResponse(r StoredResponse) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.responses[r.ID] = r
}

// GetResponse fetches a response by ID.
func (s *Store) GetResponse(id string) (StoredResponse, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	r, ok := s.responses[id]
	return r, ok
}

// ListResponses returns all stored responses sorted newest-first.
func (s *Store) ListResponses() []StoredResponse {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]StoredResponse, 0, len(s.responses))
	for _, r := range s.responses {
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].CreatedAt > out[j].CreatedAt })
	return out
}

// DeleteResponse removes a response by ID, returning true if it existed.
func (s *Store) DeleteResponse(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.responses[id]; !ok {
		return false
	}
	delete(s.responses, id)
	return true
}

// SaveFile stores an uploaded file and returns its metadata.
func (s *Store) SaveFile(filename, purpose string, content []byte) StoredFile {
	f := StoredFile{
		ID:        newObjectID("file"),
		Object:    "file",
		Bytes:     len(content),
		CreatedAt: time.Now().Unix(),
		Filename:  filename,
		Purpose:   purpose,
		Content:   append([]byte(nil), content...),
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.files[f.ID] = f
	return f
}

// GetFile fetches a file by ID.
func (s *Store) GetFile(id string) (StoredFile, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	f, ok := s.files[id]
	return f, ok
}

// ListFiles returns all stored files sorted newest-first.
func (s *Store) ListFiles() []StoredFile {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]StoredFile, 0, len(s.files))
	for _, f := range s.files {
		out = append(out, f)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].CreatedAt > out[j].CreatedAt })
	return out
}

// DeleteFile deletes a file by ID.
func (s *Store) DeleteFile(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.files[id]; !ok {
		return false
	}
	delete(s.files, id)
	return true
}

// CreateVectorStore creates a new vector store, optionally indexing existing file IDs.
func (s *Store) CreateVectorStore(name string, fileIDs []string, metadata map[string]string) VectorStoreRecord {
	s.mu.Lock()
	defer s.mu.Unlock()

	rec := &VectorStoreRecord{
		ID:        newObjectID("vs"),
		Object:    "vector_store",
		Name:      name,
		CreatedAt: time.Now().Unix(),
		Status:    "completed",
		Metadata:  metadata,
	}
	for _, fid := range fileIDs {
		if f, ok := s.files[fid]; ok {
			rec.Documents = append(rec.Documents, VectorDocument{
				ID:       f.ID,
				Filename: f.Filename,
				Text:     string(f.Content),
			})
		}
	}
	s.vectorStores[rec.ID] = rec
	return *rec
}

// GetVectorStore retrieves a vector store by ID.
func (s *Store) GetVectorStore(id string) (VectorStoreRecord, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	rec, ok := s.vectorStores[id]
	if !ok {
		return VectorStoreRecord{}, false
	}
	return *rec, true
}

// ListVectorStores returns all vector stores sorted newest-first.
func (s *Store) ListVectorStores() []VectorStoreRecord {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]VectorStoreRecord, 0, len(s.vectorStores))
	for _, rec := range s.vectorStores {
		out = append(out, *rec)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].CreatedAt > out[j].CreatedAt })
	return out
}

// DeleteVectorStore removes a vector store by ID.
func (s *Store) DeleteVectorStore(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.vectorStores[id]; !ok {
		return false
	}
	delete(s.vectorStores, id)
	return true
}

// SearchVectorStore ranks documents in a vector store by token overlap against query.
func (s *Store) SearchVectorStore(id, query string, maxResults int) ([]VectorSearchResult, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	rec, ok := s.vectorStores[id]
	if !ok {
		return nil, false
	}
	if maxResults <= 0 {
		maxResults = 10
	}

	terms := tokenize(query)
	results := make([]VectorSearchResult, 0, len(rec.Documents))
	for _, doc := range rec.Documents {
		score := lexicalScore(terms, doc.Text)
		if score == 0 && len(terms) > 0 {
			continue
		}
		results = append(results, VectorSearchResult{
			FileID:   doc.ID,
			Filename: doc.Filename,
			Score:    score,
			Content:  []ResponseContent{{Type: "text", Text: doc.Text}},
		})
	}

	sort.Slice(results, func(i, j int) bool { return results[i].Score > results[j].Score })
	if len(results) > maxResults {
		results = results[:maxResults]
	}
	return results, true
}

func tokenize(s string) []string {
	fields := strings.Fields(strings.ToLower(s))
	out := make([]string, 0, len(fields))
	for _, f := range fields {
		trimmed := strings.Trim(f, ".,;:!?\"'()[]{}")
		if trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

func lexicalScore(terms []string, text string) float64 {
	if len(terms) == 0 {
		return 1.0
	}
	lower := strings.ToLower(text)
	matched := 0
	for _, term := range terms {
		if strings.Contains(lower, term) {
			matched++
		}
	}
	return float64(matched) / float64(len(terms))
}

const objectIDBytes = 8

func newObjectID(prefix string) string {
	buf := make([]byte, objectIDBytes)
	_, _ = rand.Read(buf)
	return fmt.Sprintf("%s_%s", prefix, hex.EncodeToString(buf))
}
