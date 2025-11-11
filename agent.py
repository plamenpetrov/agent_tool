from google.genai import types
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.runners import InMemoryRunner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search, AgentTool, ToolContext
from google.adk.code_executors import BuiltInCodeExecutor
import asyncio
import sys
import os

# --- Configuration Constants ---
MCP_MODEL = "gemini-2.5-flash-lite"

# --- Logging and Debug Utilities ---
def show_python_code_and_result(response):
    """Prints the Python code generated and executed by the agent."""
    for i in range(len(response)):
        # Check if the response contains a valid function call result from the code executor
        if (
                (response[i].content.parts)
                and (response[i].content.parts[0])
                and (response[i].content.parts[0].function_response)
                and (response[i].content.parts[0].function_response.response)
        ):
            response_code = response[i].content.parts[0].function_response.response
            if "result" in response_code and response_code["result"] != "```":
                if "tool_code" in response_code["result"]:
                    print(
                        "\nGenerated Python Code >> ",
                        response_code["result"].replace("tool_code", ""),
                    )
                else:
                    print("\nGenerated Python Response >> ", response_code["result"])


retry_config = types.HttpRetryOptions(
    attempts=5,  # Maximum retry attempts
    exp_base=7,  # Delay multiplier
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504],  # Retry on these HTTP errors
)


# --- Tool Definitions (Simulated API Calls) ---

def get_fee_for_payment_method(method: str) -> dict:
    """Looks up the transaction fee percentage for a given payment method.

    Args:
        method: The name of the payment method.

    Returns:
        Dictionary with status and fee information.
        Success: {"status": "success", "fee_percentage": 0.02}
    """
    fee_database = {
        "platinum credit card": 0.02,  # 2%
        "gold debit card": 0.035,  # 3.5%
        "bank transfer": 0.01,  # 1%
    }

    fee = fee_database.get(method.lower())
    if fee is not None:
        return {"status": "success", "fee_percentage": fee}
    else:
        return {
            "status": "error",
            "error_message": f"Payment method '{method}' not found",
        }


def get_exchange_rate(base_currency: str, target_currency: str) -> dict:
    """Looks up and returns the exchange rate between two currencies.

    Args:
        base_currency: The ISO 4217 currency code (e.g., "USD").
        target_currency: The ISO 4217 currency code (e.g., "EUR").

    Returns:
        Dictionary with status and rate information.
        Success: {"status": "success", "rate": 0.93}
    """
    rate_database = {
        "usd": {
            "eur": 0.93,
            "inr": 83.58,  # Indian Rupee
        }
    }

    base = base_currency.lower()
    target = target_currency.lower()

    rate = rate_database.get(base, {}).get(target)
    if rate is not None:
        return {"status": "success", "rate": rate}
    else:
        return {
            "status": "error",
            "error_message": f"Unsupported currency pair: {base_currency}/{target_currency}",
        }


# --- Calculation Agent (Auxiliary Agent/Tool) ---
# This agent is designed ONLY to perform arithmetic calculations using Python.
calculation_agent = LlmAgent(
    name="calculation_agent",
    model=Gemini(model="gemini-2.5-flash-lite"),
    instruction="You are a dedicated Python code executor for arithmetic only. "
                "For any math request, you MUST generate and execute Python code using the built_in_code_executor tool. "
                "Provide the final calculation result.",

    # 1. CRITICAL FIX: Assign the executor to the code_executor parameter.
    code_executor=BuiltInCodeExecutor(),

    # 2. REMOVE the problematic line that was causing the error.
    # The executor's tool interface is now automatically available via the code_executor parameter.
    # tools=[AgentTool(agent=BuiltInCodeExecutor())] # <--- REMOVE THIS LINE
    tools=[],  # Tools list can be empty or omitted
)

# --- Primary Agents ---

# Agent 1: Basic Currency Agent (Not used in the run, but provided in the original code)
currency_agent = LlmAgent(
    name="currency_agent",
    model=Gemini(model=MCP_MODEL, retry_options=retry_config),
    instruction="""You are a smart currency conversion assistant.
    ... [Original instructions, omitted for brevity] ...
    """,
    tools=[get_fee_for_payment_method, get_exchange_rate],
)

# Agent 2: Enhanced Currency Agent (Uses Calculation Agent)
enhanced_currency_agent = LlmAgent(
    name="enhanced_currency_agent",
    model=Gemini(model=MCP_MODEL, retry_options=retry_config),
    instruction="""You are a smart currency conversion assistant. You must strictly follow these steps and use the available tools.

  For any currency conversion request:

   1. Get Transaction Fee: Use the get_fee_for_payment_method() tool to determine the transaction fee.
   2. Get Exchange Rate: Use the get_exchange_rate() tool to get the currency conversion rate.
   3. Error Check: After each tool call, you must check the "status" field in the response. If the status is "error", you must stop and clearly explain the issue to the user.
   4. Calculate Final Amount (CRITICAL): You are strictly prohibited from performing any arithmetic calculations yourself. You must use the calculation_agent tool to generate Python code that calculates the final converted amount. This 
      code will use the fee information from step 1 and the exchange rate from step 2.
   5. Provide Detailed Breakdown: In your summary, you must:
       * State the final converted amount.
       * Explain how the result was calculated, including:
           * The fee percentage and the fee amount in the original currency.
           * The amount remaining after deducting the fee.
           * The exchange rate applied.
    """,
    tools=[
        get_fee_for_payment_method,
        get_exchange_rate,
        AgentTool(agent=calculation_agent),  # Using the auxiliary agent as a tool
    ],
)


async def main():
    # Check for the key passed as a command-line argument
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg.startswith("GOOGLE_API_KEY="):
            # Extract the key value
            api_key_value = arg.split("=")[1]
            # Set the environment variable immediately
            os.environ["GOOGLE_API_KEY"] = api_key_value
            print("API Key loaded from command-line argument.")

    # 1. Initialize the Runner and Session Service
    enhanced_runner = InMemoryRunner(agent=enhanced_currency_agent)

    print("Running Agent...")

    response = await enhanced_runner.run_debug(
        "Convert 1,250 USD to INR using a Bank Transfer. Show me the precise calculation."
    )

    # 3. Display Results
    print("\n--- Final Agent Response ---")
    final_event = response[-1]

    # Check if the final event is a message and has parts
        # The conversational text is typically stored in the 'text' attribute of the Part object
    print(final_event.content.parts[0].text)
    # show_python_code_and_result(response)
    print("----------------------------")


# Use asyncio to run the async main function
if __name__ == "__main__":
    asyncio.run(main())