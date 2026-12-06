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

package ogxclient

import (
	"context"
	"fmt"
	"net/http"

	llamastackclient "github.com/llamastack/llama-stack-client-go"
	"github.com/llamastack/llama-stack-client-go/option"
	ogxiov1beta1 "github.com/ogx-ai/ogx-k8s-operator/api/v1beta1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
)

// Client wraps the generated OGX/LlamaStack Go SDK for operator control-plane
// communication with managed OGXServer instances.
type Client struct {
	sdk llamastackclient.Client
}

// New returns a Client targeting baseURL using the provided httpClient.
// Retries are disabled because the Kubernetes controller loop manages requeues.
func New(baseURL string, httpClient *http.Client) *Client {
	opts := []option.RequestOption{
		option.WithBaseURL(baseURL),
		option.WithMaxRetries(0),
	}
	if httpClient != nil {
		opts = append(opts, option.WithHTTPClient(httpClient))
	}
	return &Client{
		sdk: llamastackclient.NewClient(opts...),
	}
}

// SDK returns a pointer to the underlying ogx-client-go SDK client so callers
// can invoke any API surface (Models, Chat, Responses, VectorStores, Files, etc.).
func (c *Client) SDK() *llamastackclient.Client {
	return &c.sdk
}

// GetProviders queries GET /v1/providers and converts the SDK response into CRD status types.
func (c *Client) GetProviders(ctx context.Context) ([]ogxiov1beta1.ProviderInfo, error) {
	providers, err := c.sdk.Providers.List(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to list providers from OGX server: %w", err)
	}
	if providers == nil {
		return nil, nil
	}

	result := make([]ogxiov1beta1.ProviderInfo, 0, len(*providers))
	for _, p := range *providers {
		result = append(result, convertProviderInfo(p))
	}
	return result, nil
}

// GetVersion queries GET /v1/version and returns the reported server version string.
func (c *Client) GetVersion(ctx context.Context) (string, error) {
	info, err := c.sdk.Inspect.Version(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to get version from OGX server: %w", err)
	}
	if info == nil {
		return "", nil
	}
	return info.Version, nil
}

// GetHealth queries GET /v1/health and returns the reported health status.
func (c *Client) GetHealth(ctx context.Context) (llamastackclient.HealthInfoStatus, error) {
	info, err := c.sdk.Inspect.Health(ctx)
	if err != nil {
		return "", fmt.Errorf("failed to get health from OGX server: %w", err)
	}
	if info == nil {
		return "", nil
	}
	return info.Status, nil
}

func convertProviderInfo(p llamastackclient.ProviderInfo) ogxiov1beta1.ProviderInfo {
	var rawConfig []byte
	if raw := p.JSON.Config.Raw(); raw != "" && raw != "null" {
		rawConfig = []byte(raw)
	}

	var health ogxiov1beta1.ProviderHealthStatus
	if status, ok := p.Health["status"]; ok {
		health.Status = status.AsString()
	}
	if msg, ok := p.Health["message"]; ok {
		health.Message = msg.AsString()
	}

	return ogxiov1beta1.ProviderInfo{
		API:          p.API,
		ProviderID:   p.ProviderID,
		ProviderType: p.ProviderType,
		Config:       apiextensionsv1.JSON{Raw: rawConfig},
		Health:       health,
	}
}
