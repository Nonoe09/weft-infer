    use super::*;

    #[test]
    fn accumulates_interleaved_content_reasoning_and_parallel_calls() {
        let mut acc = Accumulator::default();
        acc.apply(&json!({"reasoning_content": "think ", "content": "Hel"}));
        acc.apply(&json!({"content": "lo"}));
        acc.apply(&json!({"reasoning_content": "ing"}));
        acc.apply(&json!({"tool_calls": [{"index": 0, "id": "a", "function": {"name": "read_file", "arguments": "{\"pa"}}]}));
        acc.apply(&json!({"tool_calls": [{"index": 1, "id": "b", "function": {"name": "list_dir", "arguments": "{}"}}]}));
        acc.apply(&json!({"tool_calls": [{"index": 0, "function": {"arguments": "th\":\"x\"}"}}]}));
        acc.finish_reason(&json!({"finish_reason": "tool_calls"}));
        let out = acc.into_outcome();
        assert_eq!(out.content, "Hello");
        assert_eq!(out.reasoning, "think ing");
        assert_eq!(out.tool_calls.len(), 2);
        assert_eq!(out.tool_calls[0].name, "read_file");
        assert_eq!(out.tool_calls[0].arguments, "{\"path\":\"x\"}");
        assert_eq!(out.finish_reason, "tool_calls");
    }

    #[test]
    fn missing_ids_and_arguments_get_safe_defaults() {
        let mut acc = Accumulator::default();
        acc.apply(&json!({"tool_calls": [{"index": 0, "function": {"name": "list_dir"}}]}));
        let out = acc.into_outcome();
        assert_eq!(out.tool_calls[0].id, "call_1");
        assert_eq!(out.tool_calls[0].arguments, "{}");
    }

    #[test]
    fn a_vision_rejection_is_explained_not_echoed() {
        let message = vision_error(400, true, "qwen2.5-7b-instruct").unwrap();
        assert!(message.contains("text-only model"), "{message}");
        assert!(message.contains("Qwen2.5-VL"), "{message}");
        assert!(vision_error(422, true, "m").is_some());
        // A plain text request keeps the raw engine error: nothing to explain.
        assert!(vision_error(400, false, "m").is_none());
        assert!(vision_error(500, true, "m").is_none());
    }

    #[test]
    fn thinking_mode_request_contract() {
        let messages = vec![json!({"role": "user", "content": "hi"})];
        let auto = build_body("m", &messages, &[], 0.2, 64, "auto");
        assert!(auto.get("enable_thinking").is_none());
        assert!(auto.get("chat_template_kwargs").is_none());
        let on = build_body("m", &messages, &[], 0.2, 64, "on");
        assert_eq!(on["enable_thinking"], json!(true));
        assert_eq!(on["chat_template_kwargs"]["enable_thinking"], json!(true));
        let off = build_body("m", &messages, &[], 0.2, 64, "off");
        assert_eq!(off["enable_thinking"], json!(false));
        assert_eq!(off["chat_template_kwargs"]["enable_thinking"], json!(false));
    }

    #[test]
    fn accumulator_still_handles_direct_reasoning() {
        let mut acc = Accumulator::default();
        acc.push_content("ok");
        acc.push_reasoning("why");
        let out = acc.into_outcome();
        assert_eq!(out.content, "ok");
        assert_eq!(out.reasoning, "why");
    }
