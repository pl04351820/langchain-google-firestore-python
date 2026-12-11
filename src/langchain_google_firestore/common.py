# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Optional

from google.cloud import firestore  # type: ignore
from google.cloud.firestore_v1.services.firestore.transports.base import (  # type: ignore
    DEFAULT_CLIENT_INFO,
)


def _with_user_agent(user_agent: str, client: Any, client_class: Any) -> Any:
    """Add `user_agent` to a client, creating a default client if none is given."""
    # google-cloud-firestore before 2.34.3 does not send the ClientInfo that a
    # client was created with: its gRPC transport reads this module-wide
    # default instead. Setting the user agent here is what puts it on the wire
    # with those releases. It is shared by every Firestore client that makes
    # its first call afterwards in the process.
    client_info = DEFAULT_CLIENT_INFO
    client_info.user_agent = user_agent
    if not client:
        client = client_class(client_info=client_info)
    client_agent = client._client_info.user_agent
    if not client_agent:
        client._client_info.user_agent = user_agent
    elif user_agent not in client_agent:
        client._client_info.user_agent = " ".join([user_agent, client_agent])
    return client


def client_with_user_agent(
    user_agent: str, client: Optional[firestore.Client] = None
) -> firestore.Client:
    return _with_user_agent(user_agent, client, firestore.Client)


def async_client_with_user_agent(
    user_agent: str, client: Optional[firestore.AsyncClient] = None
) -> firestore.AsyncClient:
    return _with_user_agent(user_agent, client, firestore.AsyncClient)
