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

package gateway_test

import (
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	llamastackclient "github.com/llamastack/llama-stack-client-go"
	"github.com/ogx-ai/ogx-k8s-operator/pkg/gateway"
	"github.com/ogx-ai/ogx-k8s-operator/pkg/ogxclient"
	"github.com/stretchr/testify/require"
)

func TestGateway_SDKConversationsPromptsDatasetsBenchmarksAndAlphaPassthrough(t *testing.T) {
	t.Parallel()

	var passthroughPath string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		passthroughPath = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"job_id":"eval-job-1","status":"scheduled"}`)
	}))
	t.Cleanup(upstream.Close)

	gw := httptest.NewServer(gateway.NewServer(gateway.Config{
		Providers: []gateway.ProviderEntry{
			{API: "inference", ProviderID: "upstream", ProviderType: "remote::vllm", BaseURL: upstream.URL},
		},
	}, upstream.Client()).Handler())
	t.Cleanup(gw.Close)

	sdk := ogxclient.New(gw.URL, gw.Client()).SDK()

	// 1. Conversations via ogx-client-go SDK
	conv, err := sdk.Conversations.New(t.Context(), llamastackclient.ConversationNewParams{
		Metadata: map[string]string{"env": "test"},
	})
	require.NoError(t, err)
	require.NotEmpty(t, conv.ID)

	gotConv, err := sdk.Conversations.Get(t.Context(), conv.ID)
	require.NoError(t, err)
	require.Equal(t, conv.ID, gotConv.ID)

	delConv, err := sdk.Conversations.Delete(t.Context(), conv.ID)
	require.NoError(t, err)
	require.True(t, delConv.Deleted)

	// 2. Prompts via ogx-client-go SDK
	prompt, err := sdk.Prompts.New(t.Context(), llamastackclient.PromptNewParams{
		Prompt:    "Summarize {{topic}}",
		Variables: []string{"topic"},
	})
	require.NoError(t, err)
	require.Equal(t, int64(1), prompt.Version)

	prompts, err := sdk.Prompts.List(t.Context())
	require.NoError(t, err)
	require.Len(t, *prompts, 1)

	// 3. Beta Datasets + DatasetIO via ogx-client-go SDK
	ds, err := sdk.Beta.Datasets.Register(t.Context(), llamastackclient.BetaDatasetRegisterParams{ //nolint:staticcheck // verify SDK compatibility
		DatasetID: llamastackclient.String("eval-ds-1"),
		Purpose:   llamastackclient.BetaDatasetRegisterParamsPurposeEvalQuestionAnswer,
		Source: llamastackclient.BetaDatasetRegisterParamsSourceUnion{
			OfRows: &llamastackclient.BetaDatasetRegisterParamsSourceRows{
				Rows: []map[string]llamastackclient.BetaDatasetRegisterParamsSourceRowsRowUnion{},
			},
		},
	})
	require.NoError(t, err)
	require.Equal(t, "eval-ds-1", ds.Identifier)

	require.NoError(t, sdk.Beta.Datasets.Appendrows(t.Context(), "eval-ds-1", llamastackclient.BetaDatasetAppendrowsParams{
		Rows: []map[string]llamastackclient.BetaDatasetAppendrowsParamsRowUnion{
			{"question": {OfString: llamastackclient.String("What is OGX?")}},
		},
	}))

	rows, err := sdk.Beta.Datasets.Iterrows(t.Context(), "eval-ds-1", llamastackclient.BetaDatasetIterrowsParams{})
	require.NoError(t, err)
	require.Len(t, rows.Data, 1)

	// 4. Alpha Benchmarks via ogx-client-go SDK
	require.NoError(t, sdk.Alpha.Benchmarks.Register(t.Context(), llamastackclient.AlphaBenchmarkRegisterParams{ //nolint:staticcheck // verify SDK compatibility
		BenchmarkID:      "mmlu-mini",
		DatasetID:        "eval-ds-1",
		ScoringFunctions: []string{"basic::equality"},
	}))

	bm, err := sdk.Alpha.Benchmarks.Get(t.Context(), "mmlu-mini")
	require.NoError(t, err)
	require.Equal(t, "mmlu-mini", bm.Identifier)

	// 5. Generic /v1alpha/* upstream passthrough
	passResp := postJSON(t, gw.Client(), gw.URL+"/v1alpha/eval/benchmarks/mmlu-mini/jobs", `{"benchmark_config":{}}`)
	defer func() { _ = passResp.Body.Close() }()
	require.Equal(t, http.StatusOK, passResp.StatusCode)
	require.Equal(t, "/v1alpha/eval/benchmarks/mmlu-mini/jobs", passthroughPath)
}
