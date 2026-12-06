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

package controllers

import (
	"context"
	"errors"
	"fmt"

	ogxiov1beta1 "github.com/ogx-ai/ogx-k8s-operator/api/v1beta1"
	"github.com/ogx-ai/ogx-k8s-operator/pkg/deploy"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	apimeta "k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	// HTTPRouteNameSuffix is the suffix for the operator-managed Gateway API HTTPRoute name.
	HTTPRouteNameSuffix = "-httproute"
	gatewayAPIGroup     = "gateway.networking.k8s.io"
	gatewayAPIVersion   = "v1"
	httpRouteKind       = "HTTPRoute"
	gatewayKind         = "Gateway"
	defaultPathPrefix   = "/"
)

var httpRouteGVK = schema.GroupVersionKind{
	Group:   gatewayAPIGroup,
	Version: gatewayAPIVersion,
	Kind:    httpRouteKind,
}

func newUnstructuredHTTPRoute() *unstructured.Unstructured {
	obj := &unstructured.Unstructured{}
	obj.SetGroupVersionKind(httpRouteGVK)
	return obj
}

func buildHTTPRouteParentRefs(refs []ogxiov1beta1.GatewayParentRef) []any {
	parentRefs := make([]any, 0, len(refs))
	for _, ref := range refs {
		entry := map[string]any{
			"group": gatewayAPIGroup,
			"kind":  gatewayKind,
			"name":  ref.Name,
		}
		if ref.Namespace != "" {
			entry["namespace"] = ref.Namespace
		}
		if ref.SectionName != "" {
			entry["sectionName"] = ref.SectionName
		}
		if ref.Port != nil {
			entry["port"] = int64(*ref.Port)
		}
		parentRefs = append(parentRefs, entry)
	}
	return parentRefs
}

// buildHTTPRoute constructs a gateway.networking.k8s.io/v1 HTTPRoute targeting the
// OGXServer Service. Works with kgateway, agentgateway, Envoy Gateway, and any
// conformant Kubernetes Gateway API implementation.
func (r *OGXServerReconciler) buildHTTPRoute(instance *ogxiov1beta1.OGXServer) (*unstructured.Unstructured, error) {
	if !gatewayRouteRequested(instance) {
		return nil, errors.New("failed to build HTTPRoute: gateway route is not enabled")
	}
	gw := instance.Spec.Network.Gateway
	if len(gw.ParentRefs) == 0 {
		return nil, errors.New("failed to build HTTPRoute: at least one parentRef is required")
	}

	pathPrefix := gw.PathPrefix
	if pathPrefix == "" {
		pathPrefix = defaultPathPrefix
	}

	spec := map[string]any{
		"parentRefs": buildHTTPRouteParentRefs(gw.ParentRefs),
		"rules": []any{
			map[string]any{
				"matches": []any{
					map[string]any{
						"path": map[string]any{
							"type":  "PathPrefix",
							"value": pathPrefix,
						},
					},
				},
				"backendRefs": []any{
					map[string]any{
						"group": "",
						"kind":  "Service",
						"name":  deploy.GetServiceName(instance),
						"port":  int64(deploy.GetServicePort(instance)),
					},
				},
			},
		},
	}

	if len(gw.Hostnames) > 0 {
		hostnames := make([]any, 0, len(gw.Hostnames))
		for _, h := range gw.Hostnames {
			hostnames = append(hostnames, h)
		}
		spec["hostnames"] = hostnames
	}

	route := newUnstructuredHTTPRoute()
	route.SetName(instance.Name + HTTPRouteNameSuffix)
	route.SetNamespace(instance.Namespace)
	route.SetLabels(map[string]string{
		"app.kubernetes.io/managed-by": "ogx-operator",
		"app.kubernetes.io/instance":   instance.Name,
	})
	route.Object["spec"] = spec

	if err := ctrl.SetControllerReference(instance, route, r.Scheme); err != nil {
		return nil, fmt.Errorf("failed to set controller reference on HTTPRoute: %w", err)
	}

	return route, nil
}

// reconcileHTTPRoute creates, updates, or deletes the Gateway API HTTPRoute.
// In Praxis mode OGX is internal-only so any operator-owned HTTPRoute is deleted.
// When Gateway API CRDs are not installed in the cluster and no route is enabled,
// NoMatchError is ignored cleanly.
func (r *OGXServerReconciler) reconcileHTTPRoute(ctx context.Context, instance *ogxiov1beta1.OGXServer) error {
	routeName := instance.Name + HTTPRouteNameSuffix
	shouldExist := !instance.Spec.IsPraxisModeEnabled() && gatewayRouteRequested(instance)

	existing := newUnstructuredHTTPRoute()
	err := r.Get(ctx, types.NamespacedName{Name: routeName, Namespace: instance.Namespace}, existing)
	if err != nil {
		if apimeta.IsNoMatchError(err) || k8serrors.IsNotFound(err) {
			if !shouldExist {
				return nil
			}
			if apimeta.IsNoMatchError(err) {
				return fmt.Errorf("failed to reconcile HTTPRoute: Gateway API CRDs (gateway.networking.k8s.io/v1) are not installed: %w", err)
			}
			return r.createHTTPRoute(ctx, instance, routeName)
		}
		return fmt.Errorf("failed to get HTTPRoute: %w", err)
	}

	if !shouldExist {
		return r.deleteOwnedHTTPRoute(ctx, instance, existing, routeName)
	}

	return r.updateOwnedHTTPRoute(ctx, instance, existing, routeName)
}

func (r *OGXServerReconciler) createHTTPRoute(ctx context.Context, instance *ogxiov1beta1.OGXServer, routeName string) error {
	route, err := r.buildHTTPRoute(instance)
	if err != nil {
		return err
	}
	log.FromContext(ctx).Info("Creating Gateway API HTTPRoute", "name", routeName)
	if createErr := r.Create(ctx, route); createErr != nil {
		return fmt.Errorf("failed to create HTTPRoute: %w", createErr)
	}
	return nil
}

func (r *OGXServerReconciler) updateOwnedHTTPRoute(
	ctx context.Context,
	instance *ogxiov1beta1.OGXServer,
	existing *unstructured.Unstructured,
	routeName string,
) error {
	logger := log.FromContext(ctx)
	if !metav1.IsControlledBy(existing, instance) {
		logger.V(1).Info("HTTPRoute not owned by this instance, skipping update", "name", routeName)
		return nil
	}

	route, err := r.buildHTTPRoute(instance)
	if err != nil {
		return err
	}
	route.SetResourceVersion(existing.GetResourceVersion())
	if updateErr := r.Update(ctx, route); updateErr != nil {
		return fmt.Errorf("failed to update HTTPRoute: %w", updateErr)
	}
	logger.V(1).Info("Updated Gateway API HTTPRoute", "name", routeName)
	return nil
}

func (r *OGXServerReconciler) deleteOwnedHTTPRoute(
	ctx context.Context,
	instance *ogxiov1beta1.OGXServer,
	existing *unstructured.Unstructured,
	routeName string,
) error {
	logger := log.FromContext(ctx)
	if !metav1.IsControlledBy(existing, instance) {
		logger.V(1).Info("HTTPRoute not owned by this instance, skipping deletion", "name", routeName)
		return nil
	}
	logger.Info("Deleting Gateway API HTTPRoute", "name", routeName)
	if err := r.Delete(ctx, existing); err != nil && !k8serrors.IsNotFound(err) {
		return fmt.Errorf("failed to delete HTTPRoute: %w", err)
	}
	return nil
}

// getHTTPRouteURL returns the primary HTTPS URL configured on spec.network.gateway.hostnames.
func (r *OGXServerReconciler) getHTTPRouteURL(instance *ogxiov1beta1.OGXServer) *string {
	if !gatewayRouteRequested(instance) || len(instance.Spec.Network.Gateway.Hostnames) == 0 {
		return nil
	}
	return buildURLString(instance.Spec.Network.Gateway.Hostnames[0])
}

func gatewayRouteRequested(instance *ogxiov1beta1.OGXServer) bool {
	return instance.Spec.Network != nil &&
		instance.Spec.Network.Gateway != nil &&
		instance.Spec.Network.Gateway.Enabled
}

// BuildHTTPRouteForTest exposes buildHTTPRoute for unit tests.
func (r *OGXServerReconciler) BuildHTTPRouteForTest(instance *ogxiov1beta1.OGXServer) (*unstructured.Unstructured, error) {
	return r.buildHTTPRoute(instance)
}

// ReconcileHTTPRouteForTest exposes reconcileHTTPRoute for unit tests.
func (r *OGXServerReconciler) ReconcileHTTPRouteForTest(ctx context.Context, instance *ogxiov1beta1.OGXServer) error {
	return r.reconcileHTTPRoute(ctx, instance)
}
