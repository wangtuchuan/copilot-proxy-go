package handler

import (
	"encoding/json"
	"testing"
)

func TestTranslateToResponsesUsesImageURLFieldForUserImages(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "gpt-5.4",
		MaxTokens: 1024,
		Messages: []AnthropicMsg{
			{
				Role: "user",
				Content: json.RawMessage(`[
					{"type":"text","text":"look at this"},
					{"type":"image","source":{"type":"base64","media_type":"image/png","data":"ZmFrZQ=="}}
				]`),
			},
		},
	}

	payload, err := translateToResponses(req, "")
	if err != nil {
		t.Fatalf("translateToResponses returned error: %v", err)
	}

	if len(payload.Input) != 1 {
		t.Fatalf("expected 1 input item, got %d", len(payload.Input))
	}

	content, ok := payload.Input[0].Content.([]any)
	if !ok {
		t.Fatalf("expected multimodal content array, got %T", payload.Input[0].Content)
	}
	if len(content) != 2 {
		t.Fatalf("expected 2 content parts, got %d", len(content))
	}

	imagePart, ok := content[1].(map[string]any)
	if !ok {
		t.Fatalf("expected image part to be an object, got %T", content[1])
	}
	if imagePart["type"] != "input_image" {
		t.Fatalf("expected image part type input_image, got %#v", imagePart["type"])
	}
	if _, exists := imagePart["url"]; exists {
		t.Fatalf("expected Responses image part to avoid url field, got %#v", imagePart)
	}
	imageURL, ok := imagePart["image_url"].(string)
	if !ok || imageURL == "" {
		t.Fatalf("expected Responses image part to include image_url, got %#v", imagePart)
	}
}

func TestConvertToolResultContentForResponsesUsesImageURLField(t *testing.T) {
	content := convertToolResultContentForResponses(json.RawMessage(`[
		{"type":"text","text":"tool output"},
		{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"aW1hZ2U="}}
	]`))

	parts, ok := content.([]any)
	if !ok {
		t.Fatalf("expected tool result content array, got %T", content)
	}
	if len(parts) != 2 {
		t.Fatalf("expected 2 content parts, got %d", len(parts))
	}

	imagePart, ok := parts[1].(map[string]any)
	if !ok {
		t.Fatalf("expected image part to be an object, got %T", parts[1])
	}
	if _, exists := imagePart["url"]; exists {
		t.Fatalf("expected tool result image part to avoid url field, got %#v", imagePart)
	}
	imageURL, ok := imagePart["image_url"].(string)
	if !ok || imageURL == "" {
		t.Fatalf("expected tool result image part to include image_url, got %#v", imagePart)
	}
}

func TestTranslateToResponsesSkipsPlaceholderReasoningHistory(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "gpt-5",
		MaxTokens: 1024,
		Messages: []AnthropicMsg{
			{
				Role:    "user",
				Content: json.RawMessage(`"hello"`),
			},
			{
				Role: "assistant",
				Content: json.RawMessage(`[
					{"type":"thinking","thinking":"Thinking...","signature":"enc@rs_123"},
					{"type":"text","text":"done"}
				]`),
			},
		},
	}

	payload, err := translateToResponses(req, "")
	if err != nil {
		t.Fatalf("translateToResponses returned error: %v", err)
	}

	if len(payload.Input) != 2 {
		t.Fatalf("expected 2 input items, got %d", len(payload.Input))
	}

	if payload.Input[1].Type != "message" {
		t.Fatalf("expected assistant history to translate as message, got %q", payload.Input[1].Type)
	}

	if len(payload.Input[1].Summary) != 0 {
		t.Fatalf("expected no reasoning summary on assistant message item, got %#v", payload.Input[1].Summary)
	}
	if payload.Input[1].ID != "" || payload.Input[1].EncryptedContent != "" {
		t.Fatalf("expected placeholder reasoning history to be omitted, got id=%q encrypted=%q", payload.Input[1].ID, payload.Input[1].EncryptedContent)
	}
	if len(payload.Input) > 2 {
		for _, item := range payload.Input[2:] {
			if item.Type == "reasoning" {
				t.Fatalf("did not expect placeholder reasoning item in payload: %#v", item)
			}
		}
	}
	for _, item := range payload.Input {
		if item.Type == "reasoning" {
			t.Fatalf("did not expect placeholder reasoning item in payload: %#v", item)
		}
	}
}

func TestTranslateToResponsesPreservesReasoningHistoryWithSummary(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "gpt-5",
		MaxTokens: 1024,
		Messages: []AnthropicMsg{
			{
				Role:    "user",
				Content: json.RawMessage(`"hello"`),
			},
			{
				Role: "assistant",
				Content: json.RawMessage(`[
					{"type":"thinking","thinking":"I checked the previous tool result and will answer directly.","signature":"enc@rs_123"},
					{"type":"text","text":"done"}
				]`),
			},
		},
	}

	payload, err := translateToResponses(req, "")
	if err != nil {
		t.Fatalf("translateToResponses returned error: %v", err)
	}

	if len(payload.Input) != 3 {
		t.Fatalf("expected 3 input items, got %d", len(payload.Input))
	}

	reasoning := payload.Input[1]
	if reasoning.Type != "reasoning" {
		t.Fatalf("expected reasoning item, got %q", reasoning.Type)
	}
	if reasoning.ID != "rs_123" {
		t.Fatalf("expected reasoning id rs_123, got %q", reasoning.ID)
	}
	if reasoning.EncryptedContent != "enc" {
		t.Fatalf("expected encrypted content enc, got %q", reasoning.EncryptedContent)
	}
	if len(reasoning.Summary) != 1 || reasoning.Summary[0].Text == "" {
		t.Fatalf("expected reasoning summary to be preserved, got %#v", reasoning.Summary)
	}
}
