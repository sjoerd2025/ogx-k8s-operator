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

package controllers_test

import (
	"context"
	"testing"

	ogxiov1beta1 "github.com/ogx-ai/ogx-k8s-operator/api/v1beta1"
	"github.com/ogx-ai/ogx-k8s-operator/controllers"
	"github.com/stretchr/testify/require"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	apimeta "k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
)

func newGatewayTestScheme(t *testing.T) *runtime.Scheme {
	t.Helper()
	s := runtime.NewScheme()
	require.NoError(t, ogxiov1beta1.AddToScheme(s))
	return s
}

func newGatewayInstance(name, namespace string, gw *ogxiov1beta1.GatewayRouteConfig) *ogxiov1beta1.OGXServer {
	return &ogxiov1beta1.OGXServer{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: namespace,
			UID:       types.UID("uid-" + name),
		},
		Spec: ogxiov1beta1.OGXServerSpec{
			Distribution: ogxiov1beta1.DistributionSpec{Name: "starter"},
			Network: &ogxiov1beta1.NetworkSpec{
				Port:    8321,
				Gateway: gw,
			},
		},
	}
}

func newHTTPRouteGVK() schema.GroupVersionKind {
	return schema.GroupVersionKind{
		Group:   "gateway.networking.k8s.io",
		Version: "v1",
		Kind:    "HTTPRoute",
	}
}

func TestBuildHTTPRoute(t *testing.T) {
	t.Parallel()

	s := newGatewayTestScheme(t)
	reconciler := &controllers.OGXServerReconciler{Scheme: s}
	listenerPort := int32(443)

	t.Run("builds valid HTTPRoute for kgateway/agentgateway/Envoy Gateway", func(t *testing.T) {
		t.Parallel()

		instance := newGatewayInstance("my-ogx", "ai-ns", &ogxiov1beta1.GatewayRouteConfig{
			Enabled: true,
			ParentRefs: []ogxiov1beta1.GatewayParentRef{
				{
					Name:        "agentgateway",
					Namespace:   "agentgateway-system",
					SectionName: "llm",
					Port:        &listenerPort,
				},
				{
					Name: "kgateway",
				},
			},
			Hostnames:  []string{"llm.example.com"},
			PathPrefix: "/v1",
		})

		route, err := reconciler.BuildHTTPRouteForTest(instance)
		require.NoError(t, err)
		require.Equal(t, "my-ogx-httproute", route.GetName())
		require.Equal(t, "ai-ns", route.GetNamespace())
		require.Equal(t, newHTTPRouteGVK(), route.GroupVersionKind())
		require.True(t, metav1.IsControlledBy(route, instance))

		parentRefs, found, err := unstructured.NestedSlice(route.Object, "spec", "parentRefs")
		require.NoError(t, err)
		require.True(t, found)
		require.Len(t, parentRefs, 2)

		firstParent, ok := parentRefs[0].(map[string]any)
		require.True(t, ok)
		require.Equal(t, "agentgateway", firstParent["name"])
		require.Equal(t, "agentgateway-system", firstParent["namespace"])
		require.Equal(t, "llm", firstParent["sectionName"])
		require.Equal(t, int64(443), firstParent["port"])

		hostnames, found, err := unstructured.NestedStringSlice(route.Object, "spec", "hostnames")
		require.NoError(t, err)
		require.True(t, found)
		require.Equal(t, []string{"llm.example.com"}, hostnames)

		rules, found, err := unstructured.NestedSlice(route.Object, "spec", "rules")
		require.NoError(t, err)
		require.True(t, found)
		require.Len(t, rules, 1)
		ruleMap, ok := rules[0].(map[string]any)
		require.True(t, ok)
		backends, ok := ruleMap["backendRefs"].([]any)
		require.True(t, ok)
		backend, ok := backends[0].(map[string]any)
		require.True(t, ok)
		require.Equal(t, "my-ogx-service", backend["name"])
		require.Equal(t, int64(8321), backend["port"])
	})

	t.Run("fails when disabled or missing parentRefs", func(t *testing.T) {
		t.Parallel()

		_, err := reconciler.BuildHTTPRouteForTest(newGatewayInstance("disabled", "default", &ogxiov1beta1.GatewayRouteConfig{Enabled: false}))
		require.Error(t, err)

		_, err = reconciler.BuildHTTPRouteForTest(newGatewayInstance("no-refs", "default", &ogxiov1beta1.GatewayRouteConfig{Enabled: true}))
		require.Error(t, err)
	})
}

func TestReconcileHTTPRouteLifecycle(t *testing.T) {
	t.Parallel()

	s := newGatewayTestScheme(t)
	fakeClient := fake.NewClientBuilder().WithScheme(s).Build()
	reconciler := &controllers.OGXServerReconciler{
		Client: fakeClient,
		Scheme: s,
	}

	instance := newGatewayInstance("gw-ogx", "default", &ogxiov1beta1.GatewayRouteConfig{
		Enabled: true,
		ParentRefs: []ogxiov1beta1.GatewayParentRef{
			{Name: "envoy-gw", Namespace: "envoy-gateway-system"},
		},
		Hostnames: []string{"ogx.example.com"},
	})

	// 1. Create
	require.NoError(t, reconciler.ReconcileHTTPRouteForTest(t.Context(), instance))
	got := &unstructured.Unstructured{}
	got.SetGroupVersionKind(newHTTPRouteGVK())
	require.NoError(t, fakeClient.Get(t.Context(), types.NamespacedName{Name: "gw-ogx-httproute", Namespace: "default"}, got))
	require.True(t, metav1.IsControlledBy(got, instance))

	// 2. Update
	instance.Spec.Network.Gateway.Hostnames = []string{"ogx-v2.example.com"}
	require.NoError(t, reconciler.ReconcileHTTPRouteForTest(t.Context(), instance))
	updated := &unstructured.Unstructured{}
	updated.SetGroupVersionKind(newHTTPRouteGVK())
	require.NoError(t, fakeClient.Get(t.Context(), types.NamespacedName{Name: "gw-ogx-httproute", Namespace: "default"}, updated))
	hostnames, _, err := unstructured.NestedStringSlice(updated.Object, "spec", "hostnames")
	require.NoError(t, err)
	require.Equal(t, []string{"ogx-v2.example.com"}, hostnames)

	// 3. Praxis mode enforces internal-only by deleting owned HTTPRoute
	praxisEnabled := true
	instance.Spec.PraxisMode = &ogxiov1beta1.PraxisModeSpec{Enabled: &praxisEnabled}
	require.NoError(t, reconciler.ReconcileHTTPRouteForTest(t.Context(), instance))
	deleted := &unstructured.Unstructured{}
	deleted.SetGroupVersionKind(newHTTPRouteGVK())
	err = fakeClient.Get(t.Context(), types.NamespacedName{Name: "gw-ogx-httproute", Namespace: "default"}, deleted)
	require.True(t, k8serrors.IsNotFound(err))
}

func TestReconcileHTTPRouteSkipsUnownedAndMissingCRD(t *testing.T) {
	t.Parallel()

	s := newGatewayTestScheme(t)

	t.Run("does not modify or delete unowned HTTPRoute", func(t *testing.T) {
		t.Parallel()

		unowned := &unstructured.Unstructured{}
		unowned.SetGroupVersionKind(newHTTPRouteGVK())
		unowned.SetName("shared-ogx-httproute")
		unowned.SetNamespace("default")
		unowned.SetLabels(map[string]string{"owner": "external"})

		fakeClient := fake.NewClientBuilder().WithScheme(s).WithObjects(unowned).Build()
		reconciler := &controllers.OGXServerReconciler{Client: fakeClient, Scheme: s}
		instance := newGatewayInstance("shared-ogx", "default", &ogxiov1beta1.GatewayRouteConfig{Enabled: false})

		require.NoError(t, reconciler.ReconcileHTTPRouteForTest(t.Context(), instance))
		stillThere := &unstructured.Unstructured{}
		stillThere.SetGroupVersionKind(newHTTPRouteGVK())
		require.NoError(t, fakeClient.Get(t.Context(), types.NamespacedName{Name: "shared-ogx-httproute", Namespace: "default"}, stillThere))
		require.Equal(t, "external", stillThere.GetLabels()["owner"])
	})

	t.Run("ignores NoKindMatchError when gateway route is disabled", func(t *testing.T) {
		t.Parallel()

		noMatchErr := &apimeta.NoKindMatchError{
			GroupKind:        schema.GroupKind{Group: "gateway.networking.k8s.io", Kind: "HTTPRoute"},
			SearchedVersions: []string{"v1"},
		}
		fakeClient := fake.NewClientBuilder().WithScheme(s).WithInterceptorFuncs(interceptor.Funcs{
			Get: func(_ context.Context, _ client.WithWatch, _ client.ObjectKey, _ client.Object, _ ...client.GetOption) error {
				return noMatchErr
			},
		}).Build()
		reconciler := &controllers.OGXServerReconciler{Client: fakeClient, Scheme: s}

		// Disabled -> no error
		disabled := newGatewayInstance("no-gw", "default", nil)
		require.NoError(t, reconciler.ReconcileHTTPRouteForTest(t.Context(), disabled))

		// Enabled -> clear actionable error
		enabled := newGatewayInstance("wants-gw", "default", &ogxiov1beta1.GatewayRouteConfig{
			Enabled:    true,
			ParentRefs: []ogxiov1beta1.GatewayParentRef{{Name: "agentgateway"}},
		})
		err := reconciler.ReconcileHTTPRouteForTest(t.Context(), enabled)
		require.Error(t, err)
		require.Contains(t, err.Error(), "Gateway API CRDs")
	})
}
