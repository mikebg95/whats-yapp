# whats-yapp reply-brain — Foundry Hosted Agent

This directory packages the whats-yapp **reply brain** as a Foundry Hosted Agent
container, exposed over the **Invocations** protocol (`POST /invocations`).

It reuses the repo's shared `app/` source (`reply_engine`, `persona`, `llm_client`,
`models`) — the brain behaves identically whether it runs locally or here. Inside the
container, `llm_client` authenticates with the platform-injected agent identity
(`DefaultAzureCredential`) and the injected `FOUNDRY_PROJECT_ENDPOINT`, and calls the
`gpt-4.1` deployment.

**The build context is the repo root** (one level up), because the image must include
`app/` — not just this folder. Use `-f agent/Dockerfile .` from the repo root.

## Payload contract

```jsonc
// POST /invocations
{
  "op": "generate_reply",
  "profile": { "relationship_type": "friendship", "writing_style": { /* ... */ } },
  "history": [ { "direction": "incoming", "content": "yo", "timestamp": "..." } ],
  "incoming": "alles goed?",
  "is_group": false,
  "group_name": ""
}
// -> { "reply": "ja gaat wel ouwe\nzit ff op de bank" }   // null = stayed silent (group SKIP)
```

## Local inner loop (no deploy)

```bash
# from repo root
docker build --platform linux/amd64 -f agent/Dockerfile -t whatsyapp-brain:v1 .
docker run --rm -p 8088:8088 \
  -e FOUNDRY_PROJECT_ENDPOINT="$FOUNDRY_PROJECT_ENDPOINT" \
  -e AZURE_AI_MODEL_DEPLOYMENT_NAME="gpt-4.1" \
  -v ~/.azure:/root/.azure \           # share az login token for DefaultAzureCredential
  whatsyapp-brain:v1

curl -X POST http://localhost:8088/invocations -H 'Content-Type: application/json' \
  -d '{"op":"generate_reply","incoming":"alles goed?","is_group":false,
       "profile":{"relationship_type":"friendship","writing_style":{"language":"Dutch","tone":"very_casual"}},
       "history":[]}'
```

Then point the local app at it: `BRAIN_LOCAL_URL=http://localhost:8088/invocations`.

## Deploy with azd (chosen path)

```bash
azd ext install microsoft.foundry          # one-time
# scaffold from this manifest (or wire azure.yaml to build context = repo root):
azd ai agent init -m agent/agent.manifest.yaml --deploy-mode code
azd provision                              # first time only (creates project, ACR, App Insights)
azd ai agent run --no-inspector            # optional local run on :8088
azd deploy                                 # builds linux/amd64 image, pushes to ACR, deploys
azd ai agent monitor --follow              # stream container logs
```

> Note: `azd ai agent init` scaffolds a single-folder sample. Because this agent ships the
> shared `app/` package from the repo root, set the service's docker build context to the
> repo root and `dockerfile: agent/Dockerfile` in the generated `azure.yaml`, or use the SDK
> path below.

## Deploy with the Python SDK / Docker (deterministic fallback)

```bash
docker build --platform linux/amd64 -f agent/Dockerfile -t <acr>.azurecr.io/whatsyapp-brain:v1 .
az acr login --name <acr>
docker push <acr>.azurecr.io/whatsyapp-brain:v1
# then project.agents.create_version(HostedAgentDefinition(
#   protocol_versions=[ProtocolVersionRecord(protocol=AgentProtocol.INVOCATIONS, version="1.0.0")],
#   cpu="0.5", memory="1Gi",
#   container_configuration=ContainerConfiguration(image="<acr>.azurecr.io/whatsyapp-brain:v1"),
#   environment_variables={"MODEL_DEPLOYMENT_NAME": "gpt-4.1"}))
# poll project.agents.get_version(...) until status == "active"
```

## RBAC
- Deploying: **Foundry Project Manager** at project scope.
- The platform-created agent identity gets **Foundry User** to call the model at runtime.
- The local app invoking this agent needs **Foundry User** (your `az login` identity).
