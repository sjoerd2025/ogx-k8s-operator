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
	"fmt"
	"regexp"
	"strings"
)

type privacyRule struct {
	kind    string
	pattern *regexp.Regexp
}

var defaultPrivacyRules = []privacyRule{
	{kind: "PRIVATE_KEY", pattern: regexp.MustCompile(`-----BEGIN [A-Z0-9 ]+ PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]+ PRIVATE KEY-----`)},
	{kind: "API_KEY", pattern: regexp.MustCompile(`\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b`)},
	{kind: "EMAIL", pattern: regexp.MustCompile(`\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b`)},
	{kind: "SSN", pattern: regexp.MustCompile(`\b\d{3}-\d{2}-\d{4}\b`)},
	{kind: "IPV4", pattern: regexp.MustCompile(`\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b`)},
}

// RedactionSession holds the bidirectional placeholder table for a single
// request/response lifecycle so redacted PII and secrets can be restored locally
// without ever leaking raw values to upstream model providers.
type RedactionSession struct {
	valueToPlaceholder map[string]string
	placeholderToValue map[string]string
	counters           map[string]int
}

// NewRedactionSession creates an empty per-request redaction ledger.
func NewRedactionSession() *RedactionSession {
	return &RedactionSession{
		valueToPlaceholder: make(map[string]string),
		placeholderToValue: make(map[string]string),
		counters:           make(map[string]int),
	}
}

// Redact replaces sensitive values in text with deterministic per-session placeholders
// such as [REDACTED_EMAIL_1] and returns the sanitized text.
func (s *RedactionSession) Redact(text string) string {
	out := text
	for _, rule := range defaultPrivacyRules {
		out = rule.pattern.ReplaceAllStringFunc(out, func(match string) string {
			if existing, ok := s.valueToPlaceholder[match]; ok {
				return existing
			}
			s.counters[rule.kind]++
			placeholder := fmt.Sprintf("[REDACTED_%s_%d]", rule.kind, s.counters[rule.kind])
			s.valueToPlaceholder[match] = placeholder
			s.placeholderToValue[placeholder] = match
			return placeholder
		})
	}
	return out
}

// Restore substitutes all placeholders recorded in this session back to their
// original values.
func (s *RedactionSession) Restore(text string) string {
	if len(s.placeholderToValue) == 0 {
		return text
	}
	out := text
	for placeholder, original := range s.placeholderToValue {
		out = strings.ReplaceAll(out, placeholder, original)
	}
	return out
}

// Count returns the number of distinct sensitive values redacted in this session.
func (s *RedactionSession) Count() int {
	return len(s.placeholderToValue)
}
