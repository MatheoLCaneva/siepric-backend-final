from unittest import TestCase

from pydantic import ValidationError

from app.main import RequirementAssetsRequest, UserInviteRequest, app


class ApiContractTest(TestCase):
    def test_operative_role_is_accepted_for_cognito_invitations(self):
        request = UserInviteRequest(
            email="responsable@entidad.com",
            display_name="Responsable de evidencia",
            role="operative",
        )

        self.assertEqual("operative", request.role)

    def test_asset_associations_require_valid_uuid_values(self):
        with self.assertRaises(ValidationError):
            RequirementAssetsRequest(asset_ids=["no-es-un-uuid"])

    def test_compliance_routes_are_registered_before_frontend_fallback(self):
        paths = set(app.openapi()["paths"]) | {route.path for route in app.routes if hasattr(route, "path")}

        expected = {
            "/api/assets",
            "/api/assets/import",
            "/api/assets/template.csv",
            "/api/evidence/{evidence_id}/download",
            "/api/evidence/{evidence_id}/review",
            "/api/documents/{document_id}/requirements/{requirement_id}/assignments",
            "/api/documents/{document_id}/requirements/{requirement_id}/evidence",
            "/api/documents/{document_id}/requirements/{requirement_id}/assets",
        }
        self.assertTrue(expected.issubset(paths))
