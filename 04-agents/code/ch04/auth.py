"""The server side of MCP authorisation, reduced to what fits on a page.

An MCP server is an OAuth *resource server*: it checks tokens, it does not
issue them. Here the "authorisation server" is a dictionary, so that the 401
flow can be run locally. A real verifier checks a signed token (a JWT) or asks
the authorisation server whether the token is valid.
"""

from __future__ import annotations

from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from pydantic import AnyHttpUrl

DEMO_TOKEN = "demo-token-for-the-book"  # not a real credential


def verifier() -> TokenVerifier:
    from ch04.server import URL

    known = {DEMO_TOKEN: AccessToken(token=DEMO_TOKEN, client_id="acme-research-agent", scopes=["filings:read"], resource=URL)}

    class StaticTokenVerifier(TokenVerifier):
        async def verify_token(self, token: str) -> AccessToken | None:
            return known.get(token)

    return StaticTokenVerifier()


def auth_settings(resource_url: str) -> AuthSettings:
    return AuthSettings(
        issuer_url=AnyHttpUrl("https://auth.kvartal.example"),  # who issues tokens for this server
        resource_server_url=AnyHttpUrl(resource_url),  # this server's own public URL
        required_scopes=["filings:read"],
        validate_token_resource=True,  # reject tokens that were issued for some other server
    )
