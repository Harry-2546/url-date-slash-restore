from collections.abc import Mapping

from dify_plugin import ModelProvider


class URLDateSlashRestoreProvider(ModelProvider):
    def validate_provider_credentials(self, credentials: Mapping) -> None:
        # Customizable models only: each model's credentials are validated by the LLM class.
        pass
