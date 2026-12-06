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
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"sync"
)

// WorkflowRecord defines a multi-step MCP/LLM workflow gated by optional
// SPIFFE ID authorization rules.
type WorkflowRecord struct {
	ID               string         `json:"id"                           yaml:"id"`
	Description      string         `json:"description,omitempty"        yaml:"description,omitempty"`
	ReadOnly         bool           `json:"read_only,omitempty"          yaml:"read_only,omitempty"`
	AllowedSPIFFEIDs []string       `json:"allowed_spiffe_ids,omitempty" yaml:"allowed_spiffe_ids,omitempty"`
	Steps            []WorkflowStep `json:"steps"                        yaml:"steps"`
}

// WorkflowStep describes a single MCP tool invocation or LLM inference step.
type WorkflowStep struct {
	ID          string         `json:"id"                     yaml:"id"`
	ConnectorID string         `json:"connector_id,omitempty" yaml:"connector_id,omitempty"`
	Tool        string         `json:"tool,omitempty"         yaml:"tool,omitempty"`
	Args        map[string]any `json:"args,omitempty"         yaml:"args,omitempty"`
	Model       string         `json:"model,omitempty"        yaml:"model,omitempty"`
	Prompt      string         `json:"prompt,omitempty"       yaml:"prompt,omitempty"`
}

// WorkflowStepResult records the execution output of one workflow step.
type WorkflowStepResult struct {
	ID     string `json:"id"`
	Kind   string `json:"kind"`
	Output string `json:"output"`
}

// WorkflowRunResult is returned by POST /v1alpha/workflows/{workflow_id}/run.
type WorkflowRunResult struct {
	ID             string               `json:"id"`
	WorkflowID     string               `json:"workflow_id"`
	Status         string               `json:"status"`
	CallerSPIFFEID string               `json:"caller_spiffe_id,omitempty"`
	Steps          []WorkflowStepResult `json:"steps"`
	Output         string               `json:"output"`
}

type workflowStore struct {
	mu        sync.RWMutex
	workflows map[string]WorkflowRecord
}

func newWorkflowStore(initial []WorkflowRecord) *workflowStore {
	ws := &workflowStore{workflows: make(map[string]WorkflowRecord, len(initial))}
	for _, wf := range initial {
		if wf.ID != "" {
			ws.workflows[wf.ID] = wf
		}
	}
	return ws
}

func (s *Server) registerWorkflowRoutes() {
	s.bindRoutes([]routeBinding{
		{"GET /v1alpha/workflows", s.handleListWorkflows},
		{"POST /v1alpha/workflows", s.handleCreateWorkflow},
		{"GET /v1alpha/workflows/{workflow_id}", s.handleGetWorkflow},
		{"DELETE /v1alpha/workflows/{workflow_id}", s.handleDeleteWorkflow},
		{"POST /v1alpha/workflows/{workflow_id}/run", s.handleRunWorkflow},
	})
}

func (s *Server) handleListWorkflows(w http.ResponseWriter, r *http.Request) {
	callerID := PeerSPIFFEID(r)
	s.workflows.mu.RLock()
	out := make([]WorkflowRecord, 0, len(s.workflows.workflows))
	for _, wf := range s.workflows.workflows {
		if authorizeWorkflowCaller(wf, callerID) {
			out = append(out, wf)
		}
	}
	s.workflows.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": out})
}

func (s *Server) handleCreateWorkflow(w http.ResponseWriter, r *http.Request) {
	var wf WorkflowRecord
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&wf); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode workflow: %v", err))
		return
	}
	if strings.TrimSpace(wf.ID) == "" {
		wf.ID = newObjectID("wf")
	}
	s.workflows.mu.Lock()
	s.workflows.workflows[wf.ID] = wf
	s.workflows.mu.Unlock()
	writeJSON(w, http.StatusOK, wf)
}

func (s *Server) handleGetWorkflow(w http.ResponseWriter, r *http.Request) {
	wf, ok := s.loadAuthorizedWorkflow(w, r)
	if !ok {
		return
	}
	writeJSON(w, http.StatusOK, wf)
}

func (s *Server) handleDeleteWorkflow(w http.ResponseWriter, r *http.Request) {
	wf, ok := s.loadAuthorizedWorkflow(w, r)
	if !ok {
		return
	}
	s.workflows.mu.Lock()
	delete(s.workflows.workflows, wf.ID)
	s.workflows.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"id": wf.ID, "object": "workflow.deleted", "deleted": true})
}

func (s *Server) handleRunWorkflow(w http.ResponseWriter, r *http.Request) {
	wf, ok := s.loadAuthorizedWorkflow(w, r)
	if !ok {
		return
	}
	var req struct {
		Input map[string]any `json:"input"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxRequestBodyBytes)).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
		writeAPIError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("failed to decode workflow input: %v", err))
		return
	}
	if req.Input == nil {
		req.Input = map[string]any{}
	}

	callerID := PeerSPIFFEID(r)
	callerAuth := strings.TrimSpace(r.Header.Get("Authorization"))
	result, err := s.executeWorkflow(r.Context(), wf, req.Input, callerID, callerAuth, s.shouldRedact(r))
	if err != nil {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusBadGateway, "upstream_error", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, result)
}

func (s *Server) loadAuthorizedWorkflow(w http.ResponseWriter, r *http.Request) (WorkflowRecord, bool) {
	id := r.PathValue("workflow_id")
	s.workflows.mu.RLock()
	wf, ok := s.workflows.workflows[id]
	s.workflows.mu.RUnlock()
	if !ok {
		writeAPIError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("workflow %q not found", id))
		return WorkflowRecord{}, false
	}
	callerID := PeerSPIFFEID(r)
	if !authorizeWorkflowCaller(wf, callerID) {
		s.errorRequests.Add(1)
		writeAPIError(w, http.StatusForbidden, "authorization_error",
			fmt.Sprintf("caller SPIFFE ID %q is not authorized for workflow %q", callerID, id))
		return WorkflowRecord{}, false
	}
	return wf, true
}

func authorizeWorkflowCaller(wf WorkflowRecord, callerSPIFFEID string) bool {
	if len(wf.AllowedSPIFFEIDs) == 0 {
		return true
	}
	if callerSPIFFEID == "" {
		return false
	}
	for _, pattern := range wf.AllowedSPIFFEIDs {
		if matchSPIFFEPattern(pattern, callerSPIFFEID) {
			return true
		}
	}
	return false
}

func matchSPIFFEPattern(pattern, spiffeID string) bool {
	p := strings.TrimSpace(pattern)
	if p == "" {
		return false
	}
	if strings.HasSuffix(p, "*") {
		return strings.HasPrefix(spiffeID, strings.TrimSuffix(p, "*"))
	}
	return p == spiffeID
}

func (s *Server) executeWorkflow(
	ctx context.Context,
	wf WorkflowRecord,
	input map[string]any,
	callerSPIFFEID, callerAuth string,
	redact bool,
) (WorkflowRunResult, error) {
	stepOutputs := make(map[string]string, len(wf.Steps))
	results := make([]WorkflowStepResult, 0, len(wf.Steps))
	var lastOutput string

	for i, step := range wf.Steps {
		stepID := step.ID
		if stepID == "" {
			stepID = fmt.Sprintf("step_%d", i+1)
		}
		kind, out, err := s.executeWorkflowStep(ctx, step, input, stepOutputs, callerSPIFFEID, callerAuth, redact)
		if err != nil {
			return WorkflowRunResult{}, fmt.Errorf("failed to execute workflow %q step %q: %w", wf.ID, stepID, err)
		}
		stepOutputs[stepID] = out
		lastOutput = out
		results = append(results, WorkflowStepResult{
			ID:     stepID,
			Kind:   kind,
			Output: out,
		})
	}

	return WorkflowRunResult{
		ID:             newObjectID("wfrun"),
		WorkflowID:     wf.ID,
		Status:         "completed",
		CallerSPIFFEID: callerSPIFFEID,
		Steps:          results,
		Output:         lastOutput,
	}, nil
}

func (s *Server) executeWorkflowStep(
	ctx context.Context,
	step WorkflowStep,
	input map[string]any,
	stepOutputs map[string]string,
	callerSPIFFEID, callerAuth string,
	redact bool,
) (string, string, error) {
	if step.ConnectorID != "" || step.Tool != "" {
		out, err := s.executeWorkflowMCPStep(ctx, step, input, stepOutputs, callerSPIFFEID, callerAuth)
		return "mcp", out, err
	}
	if step.Model != "" || step.Prompt != "" {
		out, err := s.executeWorkflowLLMStep(ctx, step, input, stepOutputs, redact)
		return "llm", out, err
	}
	return "", "", errors.New("failed to determine step type: specify connector_id/tool or model/prompt")
}

func (s *Server) executeWorkflowMCPStep(
	ctx context.Context,
	step WorkflowStep,
	input map[string]any,
	stepOutputs map[string]string,
	callerSPIFFEID, callerAuth string,
) (string, error) {
	s.spec.mu.RLock()
	conn, ok := s.spec.connectors[step.ConnectorID]
	s.spec.mu.RUnlock()
	if !ok || conn.URL == "" {
		return "", fmt.Errorf("failed to resolve MCP connector %q", step.ConnectorID)
	}

	auth := conn.Authorization
	if auth == "" {
		auth = callerAuth
	}
	headers := make(map[string]string, len(conn.Headers)+1)
	for k, v := range conn.Headers {
		headers[k] = v
	}
	if callerSPIFFEID != "" {
		headers["X-Ogx-Client-Spiffe-Id"] = callerSPIFFEID
	}

	args := interpolateMap(step.Args, input, stepOutputs)
	client := NewMCPClient(conn.URL, auth, headers, s.router.httpClient)
	return client.CallTool(ctx, step.Tool, args)
}

func (s *Server) executeWorkflowLLMStep(
	ctx context.Context,
	step WorkflowStep,
	input map[string]any,
	stepOutputs map[string]string,
	redact bool,
) (string, error) {
	prompt := interpolateTemplate(step.Prompt, input, stepOutputs)
	candidates, resolvedModel := s.router.ResolveCandidates(step.Model)
	payload := map[string]any{
		"model": resolvedModel,
		"messages": []any{
			map[string]any{"role": "user", "content": prompt},
		},
	}
	var redactor *RedactionSession
	if redact {
		redactor = NewRedactionSession()
	}
	status, body, _, err := s.router.ForwardJSON(ctx, candidates, "/chat/completions", payload, resolvedModel, redactor)
	if err != nil {
		return "", err
	}
	if status >= http.StatusBadRequest {
		return "", fmt.Errorf("failed to run LLM step: upstream HTTP %d: %s", status, strings.TrimSpace(string(body)))
	}
	resp, convErr := chatCompletionToStoredResponse(body, resolvedModel)
	if convErr != nil {
		return "", convErr
	}
	return resp.OutputText, nil
}

func interpolateMap(src map[string]any, input map[string]any, stepOutputs map[string]string) map[string]any {
	if len(src) == 0 {
		return map[string]any{}
	}
	out := make(map[string]any, len(src))
	for k, v := range src {
		out[k] = interpolateValue(v, input, stepOutputs)
	}
	return out
}

func interpolateValue(v any, input map[string]any, stepOutputs map[string]string) any {
	switch val := v.(type) {
	case string:
		return interpolateTemplate(val, input, stepOutputs)
	case map[string]any:
		return interpolateMap(val, input, stepOutputs)
	case []any:
		out := make([]any, len(val))
		for i, elem := range val {
			out[i] = interpolateValue(elem, input, stepOutputs)
		}
		return out
	default:
		return v
	}
}

func interpolateTemplate(tmpl string, input map[string]any, stepOutputs map[string]string) string {
	out := tmpl
	for k, v := range input {
		out = strings.ReplaceAll(out, "{{input."+k+"}}", fmt.Sprint(v))
	}
	for id, val := range stepOutputs {
		out = strings.ReplaceAll(out, "{{steps."+id+".output}}", val)
	}
	return out
}
