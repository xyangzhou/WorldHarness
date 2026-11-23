"""Run a public task against a robot endpoint with worldharness run --help."""
import os
from pathlib import Path

from .agent.context_session import ContextChatSession
from .agent.mcp_environment import MCPRobotEnvironment
from .agent.prompts import PromptAssembler
from .agent.terminal_qa import answer_questions
from .agent.vercel_session import VercelChatSession, VercelResponsesSession
from .agent.zero_shot import run_episode


def create_agent(policy, public_task, episode, output, world_observation):
    """Construct the WIA model session from the evaluation's provider settings."""
    from .agent.anthropic_messages import AnthropicMessagesSession
    from .agent.responses_context import ResponsesContextSession

    options = dict(policy)
    backend = options.pop("backend", "openai_chat_completions")
    options.pop("type", None)
    options["api_key"] = os.environ.get(options.pop("api_key_env", "AI_GATEWAY_API_KEY"), "")
    options["timeout_s"] = options.pop("model_timeout", 120)
    gateway = options.get("base_url", "").rstrip("/") == "https://ai-gateway.vercel.sh/v1"
    if backend == "local_http":
        options.setdefault("temperature", 0)
        options.setdefault("max_output_tokens", 1024)
        options.setdefault("chat_template_kwargs", {"enable_thinking": False})
        options["provider"] = "vllm"
    elif backend != "openai_chat_completions":
        options.pop("provider", None)
    session = {
        "openai_chat_completions": VercelChatSession if gateway else ContextChatSession,
        "openai_responses": VercelResponsesSession if gateway else ResponsesContextSession,
        "anthropic_messages": AnthropicMessagesSession,
        "local_http": ContextChatSession,
    }[backend]
    agent = session(public_task=public_task, episode_configuration=episode, output=output,
                    assembler=PromptAssembler(world_observation=world_observation), **options)
    agent.backend = backend
    return agent


async def run(url, task, config, output, *, on_observation=None):
    """Run the task's public instructions and optionally return terminal answers for grading."""
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    settings = config.get("evaluation", {})
    limit = settings.get("max_steps", -1)
    steps = task["max_steps"] if limit == -1 else min(task["max_steps"], limit)
    episode = dict(episode_id=task["episode_id"], max_steps=steps, world_mode="run",
                   world_advances_during_inference=True, observation_condition="current",
                   action_mode=task["action_mode"], run_mode="benchmark")
    if task.get("temporal_policy"):
        episode["temporal_policy"] = task["temporal_policy"]
    agent = create_agent(config["policy"], task["public_task"], episode, output,
                         settings.get("world_observation_log", True))
    questions = task.get("questions", [])
    agent.terminal_qa_spec = {"questions": questions} if questions else None
    async with MCPRobotEnvironment(url, run_id=episode["episode_id"], task_text=task["instruction"],
                                   action_mode=episode["action_mode"]) as robot:
        robot.temporal_policy = task.get("temporal_policy")
        robot.survey_limit = task.get("survey_limit")
        robot.on_observation = on_observation
        summary = await run_episode(robot, agent, output, max_steps=steps, action_mode=episode["action_mode"])
        answer = None
        if questions and settings.get("terminal_qa", True) and summary["termination_reason"] in ("max_steps", "model_done"):
            answer = await answer_questions(agent, agent.terminal_qa_spec, robot.last_observation, summary)
    return summary, answer
