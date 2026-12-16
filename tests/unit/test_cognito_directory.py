from unittest import TestCase

from botocore.exceptions import ClientError

from app.cognito_directory import (
    CognitoDirectoryError,
    CognitoUserAlreadyExists,
    CognitoUserDirectory,
)
from app.config import AuthSettings


class FakeCognitoClient:
    def __init__(self):
        self.calls = []
        self.create_response = {
            "User": {
                "Username": "persona@entidad.test",
                "Attributes": [
                    {"Name": "sub", "Value": "subject-123"},
                    {"Name": "email", "Value": "persona@entidad.test"},
                ],
            }
        }
        self.create_error = None
        self.errors = {}

    def admin_create_user(self, **kwargs):
        self.calls.append(("create", kwargs))
        if self.create_error:
            raise self.create_error
        return self.create_response

    def admin_get_user(self, **kwargs):
        self.calls.append(("get", kwargs))
        return {"UserAttributes": [{"Name": "sub", "Value": "subject-from-get"}]}

    def admin_delete_user(self, **kwargs):
        self.calls.append(("delete", kwargs))
        self._maybe_fail("delete")

    def admin_disable_user(self, **kwargs):
        self.calls.append(("disable", kwargs))
        self._maybe_fail("disable")

    def admin_enable_user(self, **kwargs):
        self.calls.append(("enable", kwargs))
        self._maybe_fail("enable")

    def admin_user_global_sign_out(self, **kwargs):
        self.calls.append(("sign_out", kwargs))
        self._maybe_fail("sign_out")

    def _maybe_fail(self, operation):
        error = self.errors.get(operation)
        if error:
            raise error


def settings() -> AuthSettings:
    return AuthSettings(
        mode="cognito",
        public_base_url="https://app.example",
        cookie_secure=True,
        cognito_region="us-east-1",
        cognito_user_pool_id="us-east-1_example",
        cognito_client_id="client-123",
        cognito_domain="https://example.auth.us-east-1.amazoncognito.com",
        require_verified_email=True,
    )


class CognitoUserDirectoryTest(TestCase):
    def setUp(self):
        self.client = FakeCognitoClient()
        self.directory = CognitoUserDirectory(settings(), client=self.client)

    def test_invite_uses_email_and_lets_cognito_generate_the_password(self):
        invited = self.directory.invite(
            email=" Persona@Entidad.Test ",
            display_name="Persona Invitada",
        )

        self.assertEqual("subject-123", invited.subject)
        self.assertEqual("persona@entidad.test", invited.email)
        _, request = self.client.calls[0]
        self.assertEqual("persona@entidad.test", request["Username"])
        self.assertEqual(["EMAIL"], request["DesiredDeliveryMediums"])
        self.assertNotIn("TemporaryPassword", request)
        self.assertIn(
            {"Name": "email_verified", "Value": "true"},
            request["UserAttributes"],
        )

    def test_invite_recovers_sub_if_create_response_omits_it(self):
        self.client.create_response = {
            "User": {
                "Username": "persona@entidad.test",
                "Attributes": [],
            }
        }

        invited = self.directory.invite(
            email="persona@entidad.test",
            display_name="Persona Invitada",
        )

        self.assertEqual("subject-from-get", invited.subject)
        self.assertEqual("get", self.client.calls[1][0])

    def test_existing_identity_is_a_conflict_and_is_never_auto_linked(self):
        for code in ("UsernameExistsException", "AliasExistsException"):
            with self.subTest(code=code):
                self.client.create_error = ClientError(
                    {
                        "Error": {
                            "Code": code,
                            "Message": "already exists",
                        }
                    },
                    "AdminCreateUser",
                )

                with self.assertRaises(CognitoUserAlreadyExists):
                    self.directory.invite(
                        email="persona@entidad.test",
                        display_name="Persona Invitada",
                    )

    def test_resend_uses_message_action_resend(self):
        self.directory.resend("persona@entidad.test")

        _, request = self.client.calls[0]
        self.assertEqual("RESEND", request["MessageAction"])
        self.assertEqual(["EMAIL"], request["DesiredDeliveryMediums"])

    def test_delete_is_a_best_effort_compensation(self):
        deleted = self.directory.delete("persona@entidad.test")

        self.assertTrue(deleted)
        self.assertEqual("delete", self.client.calls[0][0])

    @staticmethod
    def _client_error(code: str) -> ClientError:
        return ClientError({"Error": {"Code": code, "Message": code}}, "Operation")

    def test_revoke_access_disables_the_account_and_signs_it_out(self):
        self.directory.revoke_access("persona@entidad.test")

        self.assertEqual(["disable", "sign_out"], [name for name, _ in self.client.calls])
        for _, request in self.client.calls:
            self.assertEqual("persona@entidad.test", request["Username"])
            self.assertEqual("us-east-1_example", request["UserPoolId"])

    def test_revoke_access_of_a_missing_identity_is_not_an_error(self):
        self.client.errors["disable"] = self._client_error("UserNotFoundException")

        self.directory.revoke_access("persona@entidad.test")

        self.assertEqual(["disable"], [name for name, _ in self.client.calls])

    def test_revoke_access_reports_provider_failures(self):
        self.client.errors["sign_out"] = self._client_error("InternalErrorException")

        with self.assertRaises(CognitoDirectoryError):
            self.directory.revoke_access("persona@entidad.test")

    def test_restore_access_enables_the_account(self):
        self.directory.restore_access("persona@entidad.test")

        self.assertEqual(["enable"], [name for name, _ in self.client.calls])

    def test_remove_signs_out_and_deletes_the_account(self):
        self.directory.remove("persona@entidad.test")

        self.assertEqual(["sign_out", "delete"], [name for name, _ in self.client.calls])

    def test_remove_of_a_missing_identity_is_not_an_error(self):
        self.client.errors["sign_out"] = self._client_error("UserNotFoundException")

        self.directory.remove("persona@entidad.test")

        self.assertEqual(["sign_out"], [name for name, _ in self.client.calls])

    def test_remove_reports_provider_failures(self):
        self.client.errors["delete"] = self._client_error("InternalErrorException")

        with self.assertRaises(CognitoDirectoryError):
            self.directory.remove("persona@entidad.test")
