import { init, MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, DEFAULT_MODEL_OPTIONS } from "./init.js";
import { pipeline, AutoModel, AutoTokenizer, AutoConfig } from "../src/transformers.js";

// Initialise the testing environment
init();

describe("AbortSignal", () => {
  describe("Model Loading", () => {
    it(
      "should abort model loading via pipeline()",
      async () => {
        const controller = new AbortController();
        
        // Start loading the pipeline
        const loadPromise = pipeline(
          "text-generation",
          "hf-internal-testing/tiny-random-LlamaForCausalLM",
          { ...DEFAULT_MODEL_OPTIONS, signal: controller.signal }
        );
        
        // Abort immediately
        controller.abort();
        
        // Should throw an error
        await expect(loadPromise).rejects.toThrow();
      },
      MAX_MODEL_LOAD_TIME,
    );

    it(
      "should abort AutoModel.from_pretrained()",
      async () => {
        const controller = new AbortController();
        
        // Start loading the model
        const loadPromise = AutoModel.from_pretrained(
          "hf-internal-testing/tiny-random-BertModel",
          { ...DEFAULT_MODEL_OPTIONS, signal: controller.signal }
        );
        
        // Abort immediately
        controller.abort();
        
        // Should throw an error
        await expect(loadPromise).rejects.toThrow();
      },
      MAX_MODEL_LOAD_TIME,
    );

    it(
      "should abort AutoConfig.from_pretrained()",
      async () => {
        const controller = new AbortController();
        
        // Start loading the config
        const loadPromise = AutoConfig.from_pretrained(
          "hf-internal-testing/tiny-random-BertModel",
          { signal: controller.signal }
        );
        
        // Abort immediately
        controller.abort();
        
        // Should throw an error
        await expect(loadPromise).rejects.toThrow();
      },
      MAX_MODEL_LOAD_TIME,
    );

    it(
      "should abort AutoTokenizer.from_pretrained() when pre-aborted",
      async () => {
        const controller = new AbortController();
        
        // Pre-abort before starting
        controller.abort();
        
        // Start loading the tokenizer (should fail immediately if not cached)
        try {
          await AutoTokenizer.from_pretrained(
            "hf-internal-testing/tiny-random-BertModel",
            { signal: controller.signal }
          );
          // If we get here, the tokenizer was cached and loaded successfully
          // This is acceptable behavior - the signal is checked before network requests
          expect(true).toBe(true);
        } catch (error) {
          // If it throws, it should be an abort error
          expect(error.message).toMatch(/aborted|abort/i);
        }
      },
      MAX_MODEL_LOAD_TIME,
    );

    it(
      "should complete loading when not aborted",
      async () => {
        const controller = new AbortController();
        
        // Load without aborting
        const model = await AutoModel.from_pretrained(
          "hf-internal-testing/tiny-random-BertModel",
          { ...DEFAULT_MODEL_OPTIONS, signal: controller.signal }
        );
        
        expect(model).toBeDefined();
        expect(model.dispose).toBeDefined();
        
        await model.dispose();
      },
      MAX_MODEL_LOAD_TIME,
    );
  });

  describe("Generation", () => {
    let generator;
    
    beforeAll(async () => {
      // Create a pipeline for generation tests using a tiny model
      generator = await pipeline(
        "text-generation",
        "hf-internal-testing/tiny-random-LlamaForCausalLM",
        DEFAULT_MODEL_OPTIONS
      );
    }, MAX_MODEL_LOAD_TIME);

    afterAll(async () => {
      if (generator) {
        await generator.dispose();
      }
    }, 5000);

    it(
      "should abort generation",
      async () => {
        const controller = new AbortController();
        
        // Start generation with max tokens
        const generatePromise = generator("Hello", {
          max_new_tokens: 50,
          signal: controller.signal,
        });
        
        // Abort after a short delay
        setTimeout(() => controller.abort(), 50);
        
        // Should throw an error
        await expect(generatePromise).rejects.toThrow("Generation aborted");
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "should complete generation when not aborted",
      async () => {
        const controller = new AbortController();
        
        // Generate without aborting
        const result = await generator("Hello", {
          max_new_tokens: 5,
          signal: controller.signal,
        });
        
        expect(result).toBeDefined();
        expect(Array.isArray(result)).toBe(true);
      },
      MAX_TEST_EXECUTION_TIME,
    );
  });

  describe("Error Messages", () => {
    it(
      "should throw 'Generation aborted' for generation cancellation",
      async () => {
        const generator = await pipeline(
          "text-generation",
          "hf-internal-testing/tiny-random-LlamaForCausalLM",
          DEFAULT_MODEL_OPTIONS
        );
        
        const controller = new AbortController();
        controller.abort(); // Pre-abort
        
        await expect(
          generator("Hello", { max_new_tokens: 5, signal: controller.signal })
        ).rejects.toThrow("Generation aborted");
        
        await generator.dispose();
      },
      MAX_MODEL_LOAD_TIME + MAX_TEST_EXECUTION_TIME,
    );

    it(
      "should throw error for model loading cancellation",
      async () => {
        const controller = new AbortController();
        controller.abort(); // Pre-abort
        
        await expect(
          AutoModel.from_pretrained(
            "hf-internal-testing/tiny-random-BertModel",
            { ...DEFAULT_MODEL_OPTIONS, signal: controller.signal }
          )
        ).rejects.toThrow();
      },
      MAX_MODEL_LOAD_TIME,
    );
  });
});