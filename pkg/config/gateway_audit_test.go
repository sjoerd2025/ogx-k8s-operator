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

package config

import (
	"testing"

	ogxiov1beta1 "github.com/ogx-ai/ogx-k8s-operator/api/v1beta1"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestExpandGeminiAndAnthropicProviders(t *testing.T) {
	t.Parallel()

	spec := &ogxiov1beta1.OGXServerSpec{
		Providers: &ogxiov1beta1.ProvidersSpec{
			Inference: &ogxiov1beta1.InferenceProvidersSpec{
				Remote: &ogxiov1beta1.InferenceRemoteProviders{
					Gemini: []ogxiov1beta1.GeminiProvider{
						{
							Endpoint: "https://generativelanguage.googleapis.com/v1beta/openai",
							APIKey:   ogxiov1beta1.SecretKeyRef{Name: "gemini-sec", Key: "api-key"},
						},
					},
					Anthropic: []ogxiov1beta1.AnthropicProvider{
						{
							APIKey: ogxiov1beta1.SecretKeyRef{Name: "anthropic-sec", Key: "api-key"},
						},
					},
				},
			},
		},
	}

	expanded, err := ExpandProviders(spec.Providers)
	require.NoError(t, err)
	require.Len(t, expanded["inference"], 2)

	require.Equal(t, "remote-gemini", expanded["inference"][0].ProviderID)
	require.Equal(t, "remote::gemini", expanded["inference"][0].ProviderType)
	require.Equal(t, "${env.OGX_REMOTE_GEMINI_API_KEY}", expanded["inference"][0].Config["api_key"])
	require.Equal(t, "https://generativelanguage.googleapis.com/v1beta/openai", expanded["inference"][0].Config["base_url"])

	require.Equal(t, "remote-anthropic", expanded["inference"][1].ProviderID)
	require.Equal(t, "remote::anthropic", expanded["inference"][1].ProviderType)
	require.Equal(t, "${env.OGX_REMOTE_ANTHROPIC_API_KEY}", expanded["inference"][1].Config["api_key"])

	envs := CollectSecretRefs(spec)
	require.Len(t, envs, 2)
}

func TestPostgresKVAndStructuredSQLStorageAndServerOverrides(t *testing.T) {
	t.Parallel()

	port := int32(5432)
	poolSize := int32(10)
	maxOverflow := int32(20)
	poolRecycle := int32(3600)
	workers := int32(4)
	refresh := int32(120)

	spec := &ogxiov1beta1.OGXServerSpec{
		Network: &ogxiov1beta1.NetworkSpec{
			Host: "0.0.0.0",
			Port: 8443,
		},
		Workload: &ogxiov1beta1.WorkloadSpec{
			Workers: &workers,
		},
		RegistryRefreshIntervalSeconds: &refresh,
		Storage: &ogxiov1beta1.StateStorageSpec{
			KV: &ogxiov1beta1.KVStorageSpec{
				Type:      "postgres",
				Host:      "pg.internal",
				Port:      &port,
				DB:        "ogx_kv",
				User:      "ogx",
				Password:  &ogxiov1beta1.SecretKeyRef{Name: "pg-sec", Key: "kv-pass"},
				TableName: "ogx_kvstore",
			},
			SQL: &ogxiov1beta1.SQLStorageSpec{
				Type:        "postgres",
				Host:        "pg.internal",
				Port:        &port,
				DB:          "ogx_sql",
				User:        "ogx",
				Password:    &ogxiov1beta1.SecretKeyRef{Name: "pg-sec", Key: "sql-pass"},
				PoolSize:    &poolSize,
				MaxOverflow: &maxOverflow,
				PoolRecycle: &poolRecycle,
			},
		},
	}

	generated, err := GenerateConfig(spec, []byte("version: '2'\napis: [inference]\n"), false)
	require.NoError(t, err)

	var parsed map[string]any
	require.NoError(t, yaml.Unmarshal([]byte(generated.ConfigYAML), &parsed))

	server, ok := parsed["server"].(map[string]any)
	require.True(t, ok)
	require.Equal(t, "0.0.0.0", server["host"])
	require.Equal(t, 8443, server["port"])
	require.Equal(t, 4, server["workers"])
	require.Equal(t, 120, server["registry_refresh_interval_seconds"])

	storageMap, ok := parsed["storage"].(map[string]any)
	require.True(t, ok)
	backends, ok := storageMap["backends"].(map[string]any)
	require.True(t, ok)
	kv, ok := backends["kv_default"].(map[string]any)
	require.True(t, ok)
	require.Equal(t, "kv_postgres", kv["type"])
	require.Equal(t, "pg.internal", kv["host"])
	require.Equal(t, 5432, kv["port"])
	require.Equal(t, "ogx_kv", kv["db"])
	require.Equal(t, "ogx_kvstore", kv["table_name"])
	require.Equal(t, "${env.OGX_STORAGE_KV_PASSWORD}", kv["password"])

	sql, ok := backends["sql_default"].(map[string]any)
	require.True(t, ok)
	require.Equal(t, "sql_postgres", sql["type"])
	require.Equal(t, "pg.internal", sql["host"])
	require.Equal(t, 10, sql["pool_size"])
	require.Equal(t, 20, sql["max_overflow"])
	require.Equal(t, 3600, sql["pool_recycle"])
	require.Equal(t, "${env.OGX_STORAGE_SQL_PASSWORD}", sql["password"])
}

func TestConnectorsConfigAndSecretRefs(t *testing.T) {
	t.Parallel()

	baseYAML := `version: "2"
apis:
  - inference
connectors:
  - connector_id: base-mcp
    connector_type: mcp
    url: https://base.internal/mcp
  - connector_id: arcade
    connector_type: mcp
    url: https://old.arcade.dev/mcp
`

	spec := &ogxiov1beta1.OGXServerSpec{
		Connectors: []ogxiov1beta1.ConnectorSpec{
			{
				ConnectorID:   "arcade",
				URL:           "https://api.arcade.dev/mcp/gw_test",
				Authorization: &ogxiov1beta1.SecretKeyRef{Name: "arcade-creds", Key: "token"},
				Headers:       map[string]string{"X-Tenant": "demo"},
			},
		},
	}

	require.NoError(t, ValidateSecretRefEnvVarNames(spec))

	generated, err := GenerateConfig(spec, []byte(baseYAML), false)
	require.NoError(t, err)

	require.Len(t, generated.EnvVars, 1)
	require.Equal(t, "OGX_CONNECTOR_ARCADE_AUTHORIZATION", generated.EnvVars[0].Name)
	require.Equal(t, "arcade-creds", generated.EnvVars[0].ValueFrom.SecretKeyRef.Name)
	require.Equal(t, "token", generated.EnvVars[0].ValueFrom.SecretKeyRef.Key)

	var parsed map[string]any
	require.NoError(t, yaml.Unmarshal([]byte(generated.ConfigYAML), &parsed))

	connectors, ok := parsed["connectors"].([]any)
	require.True(t, ok)
	require.Len(t, connectors, 2)

	baseConn, ok := connectors[0].(map[string]any)
	require.True(t, ok)
	require.Equal(t, "base-mcp", baseConn["connector_id"])

	arcadeConn, ok := connectors[1].(map[string]any)
	require.True(t, ok)
	require.Equal(t, "arcade", arcadeConn["connector_id"])
	require.Equal(t, "mcp", arcadeConn["connector_type"])
	require.Equal(t, "https://api.arcade.dev/mcp/gw_test", arcadeConn["url"])
	require.Equal(t, "${env.OGX_CONNECTOR_ARCADE_AUTHORIZATION}", arcadeConn["authorization"])
}
