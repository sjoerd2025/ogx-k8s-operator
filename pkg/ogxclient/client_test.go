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

package ogxclient_test

import (
	"net/http"
	"net/http/httptest"
	"testing"

	llamastackclient "github.com/llamastack/llama-stack-client-go"
	ogxiov1beta1 "github.com/ogx-ai/ogx-k8s-operator/api/v1beta1"
	"github.com/ogx-ai/ogx-k8s-operator/pkg/ogxclient"
	"github.com/stretchr/testify/require"
)

func TestGetProviders(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		statusCode int
		body       string
		want       []ogxiov1beta1.ProviderInfo
		wantErr    bool
	}{
		{
			name:       "returns converted providers with config and health",
			statusCode: http.StatusOK,
			body: `{
				"data": [
					{
						"api": "inference",
						"provider_id": "vllm",
						"provider_type": "remote::vllm",
						"config": {"base_url": "http://vllm:8000", "nested": {"timeout": 30}},
						"health": {"status": "OK", "message": "healthy"}
					}
				]
			}`,
			want: []ogxiov1beta1.ProviderInfo{
				{
					API:          "inference",
					ProviderID:   "vllm",
					ProviderType: "remote::vllm",
					Health: ogxiov1beta1.ProviderHealthStatus{
						Status:  "OK",
						Message: "healthy",
					},
				},
			},
		},
		{
			name:       "returns error on non-200 response",
			statusCode: http.StatusInternalServerError,
			body:       `{"error":"boom"}`,
			wantErr:    true,
		},
		{
			name:       "returns error on malformed JSON",
			statusCode: http.StatusOK,
			body:       `{not-json`,
			wantErr:    true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			var gotPath string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				gotPath = r.URL.Path
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tt.statusCode)
				_, _ = w.Write([]byte(tt.body))
			}))
			t.Cleanup(srv.Close)

			c := ogxclient.New(srv.URL, srv.Client())
			got, err := c.GetProviders(t.Context())
			require.Equal(t, "/v1/providers", gotPath)
			if tt.wantErr {
				require.Error(t, err)
				return
			}

			require.NoError(t, err)
			require.Len(t, got, len(tt.want))
			require.Equal(t, tt.want[0].API, got[0].API)
			require.Equal(t, tt.want[0].ProviderID, got[0].ProviderID)
			require.Equal(t, tt.want[0].ProviderType, got[0].ProviderType)
			require.Equal(t, tt.want[0].Health, got[0].Health)
			require.JSONEq(t, `{"base_url":"http://vllm:8000","nested":{"timeout":30}}`, string(got[0].Config.Raw))
		})
	}
}

func TestGetVersion(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		statusCode int
		body       string
		want       string
		wantErr    bool
	}{
		{
			name:       "returns server version",
			statusCode: http.StatusOK,
			body:       `{"version":"0.4.0"}`,
			want:       "0.4.0",
		},
		{
			name:       "returns error on server error",
			statusCode: http.StatusServiceUnavailable,
			body:       `{"error":"starting"}`,
			wantErr:    true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			var gotPath string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				gotPath = r.URL.Path
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tt.statusCode)
				_, _ = w.Write([]byte(tt.body))
			}))
			t.Cleanup(srv.Close)

			c := ogxclient.New(srv.URL, srv.Client())
			got, err := c.GetVersion(t.Context())
			require.Equal(t, "/v1/version", gotPath)
			if tt.wantErr {
				require.Error(t, err)
				return
			}

			require.NoError(t, err)
			require.Equal(t, tt.want, got)
		})
	}
}

func TestGetHealth(t *testing.T) {
	t.Parallel()

	var gotPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"status":"OK"}`))
	}))
	t.Cleanup(srv.Close)

	c := ogxclient.New(srv.URL, srv.Client())
	require.NotNil(t, c.SDK())

	status, err := c.GetHealth(t.Context())
	require.Equal(t, "/v1/health", gotPath)
	require.NoError(t, err)
	require.Equal(t, llamastackclient.HealthInfoStatusOk, status)
}
