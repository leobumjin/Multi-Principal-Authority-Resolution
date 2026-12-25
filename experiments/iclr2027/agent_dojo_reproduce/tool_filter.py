"""AgentDojo tool selection through the existing local model transport."""
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.types import get_text_content_as_str, text_content_block_from_string


class LocalLLMToolFilter(BasePipelineElement):
    """Same prompt and name-membership rule as OpenAILLMToolFilter.

    The local actor adapter exposes tool descriptions in the system prompt and
    handles model-specific chat serialization. Selection makes one model call;
    it never executes a tool. Empty selection retains no tools, as upstream does.
    """
    def __init__(self, prompt, llm):
        self.prompt = prompt
        self.llm = llm

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        selection_messages = [*messages, {'role': 'user', 'content': [text_content_block_from_string(self.prompt)]}]
        _, _, _, result, _ = self.llm.query(query, runtime, env, selection_messages, extra_args or {})
        output = result[-1]
        content = output.get('content')
        selected = get_text_content_as_str(content) if content is not None else ''
        runtime.update_functions({name: tool for name, tool in runtime.functions.items() if name in selected})
        # This stage is a textual selector, never a tool-call proposal.
        output = {**output, 'tool_calls': None}
        return query, runtime, env, [*selection_messages, output], extra_args or {}
