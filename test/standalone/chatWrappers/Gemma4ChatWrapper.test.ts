import {describe, expect, test} from "vitest";
import {ChatHistoryItem, Gemma4ChatWrapper} from "../../../src/index.js";
import {defaultChatSystemPrompt} from "../../../src/config.js";


describe("Gemma4ChatWrapper", () => {
    const conversationHistory: ChatHistoryItem[] = [{
        type: "system",
        text: defaultChatSystemPrompt
    }, {
        type: "user",
        text: "Hi there!"
    }, {
        type: "model",
        response: ["Hello!"]
    }];
    const conversationHistoryWithThought: ChatHistoryItem[] = [{
        type: "system",
        text: defaultChatSystemPrompt
    }, {
        type: "user",
        text: "What is 2+2?"
    }, {
        type: "model",
        response: [
            {type: "segment", segmentType: "thought", text: "simple arithmetic", ended: true},
            "4"
        ]
    }, {
        type: "user",
        text: "And 3+3?"
    }, {
        type: "model",
        response: [
            {type: "segment", segmentType: "thought", text: "also simple", ended: true},
            "6"
        ]
    }];

    test("native system message turn is emitted", () => {
        const chatWrapper = new Gemma4ChatWrapper({reasoning: false});
        const {contextText} = chatWrapper.generateContextState({chatHistory: conversationHistory});
        const serialized = JSON.stringify(contextText.toJSON());

        expect(serialized).toContain("<|turn>system");
        expect(serialized).toContain("<|turn>user");
        expect(serialized).toContain("<|turn>model");
        expect(serialized).toContain("<turn|>");
        expect(serialized).toContain("Hi there!");
        expect(serialized).toContain("Hello!");
    });

    test("reasoning flag prepends <|think|> to system", () => {
        const chatWrapper = new Gemma4ChatWrapper({reasoning: true});
        const {contextText} = chatWrapper.generateContextState({chatHistory: conversationHistory});
        const serialized = JSON.stringify(contextText.toJSON());

        expect(serialized).toContain("<|think|>");
    });

    test("keepOnlyLastThought drops prior thought segments", () => {
        const onlyLast = new Gemma4ChatWrapper({reasoning: false, keepOnlyLastThought: true});
        const keepAll = new Gemma4ChatWrapper({reasoning: false, keepOnlyLastThought: false});

        const {contextText: onlyLastText} = onlyLast.generateContextState({chatHistory: conversationHistoryWithThought});
        const {contextText: keepAllText} = keepAll.generateContextState({chatHistory: conversationHistoryWithThought});

        const onlyLastStr = JSON.stringify(onlyLastText.toJSON());
        const keepAllStr = JSON.stringify(keepAllText.toJSON());

        expect(onlyLastStr).not.toContain("simple arithmetic");
        expect(onlyLastStr).toContain("also simple");

        expect(keepAllStr).toContain("simple arithmetic");
        expect(keepAllStr).toContain("also simple");
    });

    test("stop triggers include turn, return, and unused24 guard", () => {
        const chatWrapper = new Gemma4ChatWrapper();
        const {stopGenerationTriggers} = chatWrapper.generateContextState({chatHistory: conversationHistory});
        const serialized = stopGenerationTriggers.map((t) => JSON.stringify(t.toJSON())).join("\n");

        expect(serialized).toContain("<turn|>");
        expect(serialized).toContain("<|return|>");
        expect(serialized).toContain("<unused24>");
    });

    test("tool-call configuration uses expected delimiters", () => {
        const chatWrapper = new Gemma4ChatWrapper();

        expect(chatWrapper.settings.supportsSystemMessages).toBe(true);
        expect(chatWrapper.settings.functions).toBeDefined();

        const callPrefix = JSON.stringify(chatWrapper.settings.functions!.call.prefix);
        const callSuffix = JSON.stringify(chatWrapper.settings.functions!.call.suffix);
        const resultPrefix = JSON.stringify(chatWrapper.settings.functions!.result.prefix);

        expect(callPrefix).toContain("<|tool_call>call:");
        expect(callSuffix).toContain("<tool_call|>");
        expect(resultPrefix).toContain("<tool_response>response:");
    });
});
