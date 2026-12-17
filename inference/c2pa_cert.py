"""Our own C2PA signing certificate, for content credentials at launch.

Decision 25 (docs/video-launch-prompt.md): every clip carries C2PA content
credentials from launch, signed with a certificate we issue ourselves until one
from a C2PA trust-list CA is bought. Readers verify the manifest and show the
signer as untrusted; the purchased chain replaces this one in the same secret,
with no code change.

The chain is an ES384 (P-384) root and a signing certificate under it, shaped as
C2PA's certificate profile requires (key usage, email-protection EKU, key
identifiers): c2pa refuses to sign with anything less. The signer reads the
curve off the key (`video_delivery.signing_alg`), so a P-256 chain made before
this, or a bought ECDSA chain on P-256, P-384 or P-521, signs with no code change.
C2PA also allows Ed25519 and RSA-PSS; a chain on one of those is refused at start
up until the signer learns it.

    python inference/c2pa_cert.py --org Centshot --out ./c2pa
    modal secret create c2pa-signing \\
        C2PA_SIGNING_CHAIN="$(cat ./c2pa/chain.pem)" \\
        C2PA_SIGNING_KEY="$(cat ./c2pa/key.pem)"

Keep key.pem out of git; the root's key is not written at all.
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


def _name(org: str, common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name), x509.NameAttribute(NameOID.ORGANIZATION_NAME, org)])


def _usage(*, sign: bool, ca: bool) -> x509.KeyUsage:
    return x509.KeyUsage(
        digital_signature=sign,
        content_commitment=False,
        key_encipherment=False,
        data_encipherment=False,
        key_agreement=False,
        key_cert_sign=ca,
        crl_sign=ca,
        encipher_only=False,
        decipher_only=False,
    )


def make_chain(
    org: str, *, days: int = 730, now: datetime.datetime | None = None, curve: ec.EllipticCurve | None = None
) -> tuple[bytes, bytes]:
    """(chain PEM, leaf first; leaf private key PEM). The root's key is discarded once it has signed.

    P-384 unless `curve` says otherwise; tests pass P-256 to prove older chains still sign.
    """
    now = now or datetime.datetime.now(datetime.timezone.utc)
    curve = curve or ec.SECP384R1()
    root_key = ec.generate_private_key(curve)
    root = (
        x509.CertificateBuilder()
        .subject_name(_name(org, f"{org} Content Credentials Root"))
        .issuer_name(_name(org, f"{org} Content Credentials Root"))
        .public_key(root_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=days + 365))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(_usage(sign=False, ca=True), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(root_key.public_key()), critical=False)
        .sign(root_key, hashes.SHA384())
    )
    leaf_key = ec.generate_private_key(curve)
    leaf = (
        x509.CertificateBuilder()
        .subject_name(_name(org, f"{org} Content Credentials"))
        .issuer_name(root.subject)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=days))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(_usage(sign=True, ca=False), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(leaf_key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(root_key.public_key()), critical=False)
        .sign(root_key, hashes.SHA384())
    )
    chain = leaf.public_bytes(serialization.Encoding.PEM) + root.public_bytes(serialization.Encoding.PEM)
    key = leaf_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    return chain, key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--org", required=True, help="The organisation named on the certificates")
    parser.add_argument("--out", type=Path, required=True, help="Folder for chain.pem and key.pem")
    parser.add_argument("--days", type=int, default=730)
    args = parser.parse_args()
    chain, key = make_chain(args.org, days=args.days)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "chain.pem").write_bytes(chain)
    (args.out / "key.pem").write_bytes(key)
    (args.out / "key.pem").chmod(0o600)
    print(f"wrote {args.out / 'chain.pem'} and {args.out / 'key.pem'}")


if __name__ == "__main__":
    main()
