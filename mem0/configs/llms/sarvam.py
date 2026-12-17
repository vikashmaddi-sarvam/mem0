from typing import Dict, Optional, Union

from mem0.configs.llms.base import BaseLlmConfig


class SarvamConfig(BaseLlmConfig):
    """
    Configuration class for Sarvam-specific parameters.
    Inherits from BaseLlmConfig and adds Sarvam-specific settings.
    """

    def __init__(
        self,
        # Base parameters
        model: Optional[Union[str, Dict]] = None,
        temperature: float = 0.1,
        api_key: Optional[str] = None,
        max_tokens: int = 2000,
        top_p: float = 0.1,
        top_k: int = 1,
        enable_vision: bool = False,
        vision_details: Optional[str] = "auto",
        reasoning_effort: Optional[str] = None,
        http_client_proxies: Optional[dict] = None,
        # Sarvam-specific parameters
        sarvam_base_url: Optional[str] = None,
    ):
        """
        Initialize Sarvam configuration.

        Args:
            model: Sarvam model name, or a dict with `name` and extra request parameters, defaults to None
                (the provider uses sarvam-105b)
            temperature: Controls randomness, defaults to 0.1
            api_key: Sarvam API key, defaults to None
            max_tokens: Maximum tokens to generate, reasoning tokens included, defaults to 2000
            top_p: Nucleus sampling parameter, defaults to 0.1
            top_k: Top-k sampling parameter, defaults to 1
            enable_vision: Enable vision capabilities, defaults to False
            vision_details: Vision detail level, defaults to "auto"
            reasoning_effort: Reasoning level sent as `reasoning_effort`, defaults to None (model default)
            http_client_proxies: HTTP client proxy settings, defaults to None
            sarvam_base_url: Sarvam API base URL, defaults to None (https://api.sarvam.ai/v2)
        """
        super().__init__(
            model=model,
            temperature=temperature,
            api_key=api_key,
            max_tokens=max_tokens,
            top_p=top_p,
            top_k=top_k,
            enable_vision=enable_vision,
            vision_details=vision_details,
            reasoning_effort=reasoning_effort,
            http_client_proxies=http_client_proxies,
        )

        # Sarvam-specific parameters
        self.sarvam_base_url = sarvam_base_url
