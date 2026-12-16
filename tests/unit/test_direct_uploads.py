import os
import unittest
from unittest import mock

os.environ.setdefault("SIEPRIC_DATA_BUCKET", "bucket-de-prueba")

from fastapi import HTTPException

from app import direct_uploads
from app.direct_uploads import UploadRequest, create_upload, resolve_upload, staging_key
from app.security import AuthenticatedUser


def _user(role="auditor"):
    return AuthenticatedUser(1, "u", "U", "t-1", "T", "t", role, True)


class FakeS3:
    def __init__(self, size=100, exists=True):
        self.size, self.exists, self.deleted = size, exists, []

    def generate_presigned_url(self, op, Params, ExpiresIn, HttpMethod):
        self.params = Params
        return "https://s3.example/" + Params["Key"]

    def head_object(self, Bucket, Key):
        if not self.exists:
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ContentLength": self.size}

    def download_file(self, bucket, key, path):
        with open(path, "wb") as handle:
            handle.write(b"%PDF-1.7 contenido")

    def delete_object(self, Bucket, Key):
        self.deleted.append(Key)


class DirectUploadTests(unittest.TestCase):
    def setUp(self):
        self.s3 = FakeS3()
        patcher = mock.patch.object(direct_uploads, "_s3", return_value=self.s3)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_presigned_url_is_scoped_to_tenant_staging_prefix(self):
        out = create_upload(UploadRequest(purpose="document", filename="norma.pdf", size=1000, content_type="application/pdf"), _user())
        self.assertTrue(self.s3.params["Key"].startswith("tenants/t-1/uploads/document/"))
        self.assertEqual(out["headers"]["x-amz-tagging"], "siepric-staging=1")
        self.assertEqual(out["method"], "PUT")

    def test_role_without_permission_is_rejected(self):
        with self.assertRaises(HTTPException) as ctx:
            create_upload(UploadRequest(purpose="document", filename="n.pdf", size=10), _user("operative"))
        self.assertEqual(ctx.exception.status_code, 403)

    def test_wrong_extension_and_size_are_rejected(self):
        with self.assertRaises(HTTPException) as ctx:
            create_upload(UploadRequest(purpose="document", filename="n.docx", size=10), _user())
        self.assertEqual(ctx.exception.status_code, 415)
        with self.assertRaises(HTTPException) as ctx:
            create_upload(UploadRequest(purpose="assets_csv", filename="a.csv", size=6 * 1024 * 1024), _user())
        self.assertEqual(ctx.exception.status_code, 413)

    def test_staged_upload_is_materialized_and_cleaned(self):
        upload_id = "a" * 32
        file, staged = resolve_upload(_user(), "document", None, upload_id, "norma.pdf")
        self.assertEqual(file.filename, "norma.pdf")
        path = staged.path
        self.assertTrue(path.exists())
        staged.cleanup()
        self.assertFalse(path.exists())
        self.assertIn(staging_key("t-1", "document", upload_id), self.s3.deleted)

    def test_missing_or_invalid_upload_is_rejected(self):
        with self.assertRaises(HTTPException) as ctx:
            resolve_upload(_user(), "document", None, "no-es-un-id", "n.pdf")
        self.assertEqual(ctx.exception.status_code, 422)
        self.s3.exists = False
        with self.assertRaises(HTTPException) as ctx:
            resolve_upload(_user(), "document", None, "b" * 32, "n.pdf")
        self.assertEqual(ctx.exception.status_code, 404)
        with self.assertRaises(HTTPException):
            resolve_upload(_user(), "document", None, None, None)


if __name__ == "__main__":
    unittest.main()
