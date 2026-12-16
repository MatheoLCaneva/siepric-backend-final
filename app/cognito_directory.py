from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from .config import AuthSettings


class CognitoDirectoryError(Exception):
    """Falla operativa de Cognito que no debe exponer datos internos al cliente."""


class CognitoUserAlreadyExists(CognitoDirectoryError):
    pass


class CognitoUserNotFound(CognitoDirectoryError):
    pass


@dataclass(frozen=True)
class InvitedCognitoUser:
    provider_username: str
    subject: str
    email: str


def _attribute(attributes: list[dict[str, Any]], name: str) -> str | None:
    for item in attributes:
        if item.get("Name") == name and item.get("Value"):
            return str(item["Value"])
    return None


class CognitoUserDirectory:
    def __init__(self, settings: AuthSettings, client=None):
        self.settings = settings
        self.client = client or boto3.client(
            "cognito-idp",
            region_name=settings.cognito_region,
        )

    @staticmethod
    def _error_code(exc: ClientError) -> str:
        return str(exc.response.get("Error", {}).get("Code", ""))

    def invite(self, *, email: str, display_name: str) -> InvitedCognitoUser:
        normalized_email = email.strip().lower()
        try:
            response = self.client.admin_create_user(
                UserPoolId=self.settings.cognito_user_pool_id,
                Username=normalized_email,
                UserAttributes=[
                    {"Name": "email", "Value": normalized_email},
                    {"Name": "email_verified", "Value": "true"},
                    {"Name": "name", "Value": display_name.strip()},
                ],
                DesiredDeliveryMediums=["EMAIL"],
            )
        except ClientError as exc:
            if self._error_code(exc) in {
                "AliasExistsException",
                "UsernameExistsException",
            }:
                raise CognitoUserAlreadyExists(
                    "La identidad ya existe en el directorio"
                ) from exc
            raise CognitoDirectoryError(
                "Cognito no pudo crear ni enviar la invitación"
            ) from exc
        except BotoCoreError as exc:
            raise CognitoDirectoryError(
                "Cognito no pudo crear ni enviar la invitación"
            ) from exc

        user = response.get("User") or {}
        provider_username = str(user.get("Username") or normalized_email)
        attributes = list(user.get("Attributes") or [])
        subject = _attribute(attributes, "sub")

        if not subject:
            try:
                detail = self.client.admin_get_user(
                    UserPoolId=self.settings.cognito_user_pool_id,
                    Username=provider_username,
                )
                subject = _attribute(list(detail.get("UserAttributes") or []), "sub")
            except (BotoCoreError, ClientError) as exc:
                self.delete(provider_username)
                raise CognitoDirectoryError(
                    "Cognito creó el usuario pero no devolvió su identificador"
                ) from exc

        if not subject:
            self.delete(provider_username)
            raise CognitoDirectoryError(
                "Cognito creó el usuario pero no devolvió su identificador"
            )

        return InvitedCognitoUser(
            provider_username=provider_username,
            subject=subject,
            email=normalized_email,
        )

    def resend(self, provider_username: str) -> None:
        try:
            self.client.admin_create_user(
                UserPoolId=self.settings.cognito_user_pool_id,
                Username=provider_username,
                MessageAction="RESEND",
                DesiredDeliveryMediums=["EMAIL"],
            )
        except ClientError as exc:
            if self._error_code(exc) == "UserNotFoundException":
                raise CognitoUserNotFound(
                    "La identidad ya no existe en Cognito"
                ) from exc
            raise CognitoDirectoryError(
                "Cognito no pudo reenviar la invitación"
            ) from exc
        except BotoCoreError as exc:
            raise CognitoDirectoryError(
                "Cognito no pudo reenviar la invitación"
            ) from exc

    def delete(self, provider_username: str) -> bool:
        """Compensación best-effort si la transacción local no se pudo completar."""
        try:
            self.client.admin_delete_user(
                UserPoolId=self.settings.cognito_user_pool_id,
                Username=provider_username,
            )
            return True
        except ClientError as exc:
            if self._error_code(exc) == "UserNotFoundException":
                return True
            return False
        except BotoCoreError:
            return False

    def _admin_user_call(self, operation: str, provider_username: str, message: str) -> None:
        try:
            getattr(self.client, operation)(
                UserPoolId=self.settings.cognito_user_pool_id,
                Username=provider_username,
            )
        except ClientError as exc:
            if self._error_code(exc) == "UserNotFoundException":
                raise CognitoUserNotFound("La identidad ya no existe en Cognito") from exc
            raise CognitoDirectoryError(message) from exc
        except BotoCoreError as exc:
            raise CognitoDirectoryError(message) from exc

    def revoke_access(self, provider_username: str) -> None:
        """Deshabilita la cuenta e invalida sus tokens de renovación en Cognito.

        Una identidad que ya no existe en el directorio se considera revocada.
        """
        try:
            self._admin_user_call(
                "admin_disable_user",
                provider_username,
                "Cognito no pudo deshabilitar la cuenta",
            )
            self._admin_user_call(
                "admin_user_global_sign_out",
                provider_username,
                "Cognito no pudo revocar las sesiones de la cuenta",
            )
        except CognitoUserNotFound:
            return

    def restore_access(self, provider_username: str) -> None:
        self._admin_user_call(
            "admin_enable_user",
            provider_username,
            "Cognito no pudo rehabilitar la cuenta",
        )

    def remove(self, provider_username: str) -> None:
        """Baja definitiva de la identidad. Si ya no existe, no hay nada que hacer."""
        try:
            self._admin_user_call(
                "admin_user_global_sign_out",
                provider_username,
                "Cognito no pudo revocar las sesiones de la cuenta",
            )
            self._admin_user_call(
                "admin_delete_user",
                provider_username,
                "Cognito no pudo eliminar la cuenta",
            )
        except CognitoUserNotFound:
            return
