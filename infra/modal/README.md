# Modal GPU services

`seed_vc_app.py` runs Seed-VC singing voice conversion on an L4 GPU. It scales to zero when
idle, so you pay only while a conversion runs (Modal's monthly free credit covers testing).

## One-time setup (no local install of models or Docker needed)

1. Create a Modal account and an API token (Settings -> API tokens).
2. Create the shared secret the backend will send:
   `modal secret create seedvc-auth SEEDVC_TOKEN=<long random string>`
   (or in the Modal dashboard: Secrets -> Custom -> name `seedvc-auth`).
3. Add GitHub repo secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, then run the
   "Deploy Seed-VC to Modal" workflow (Actions tab). The deploy happens on GitHub's runner.
4. Copy the printed `https://<workspace>--seed-vc-web.modal.run` URL into the backend as
   `SEEDVC_URL`, and the same token as `SEEDVC_TOKEN`.

The first conversion downloads model weights (~1 GB) into the `seedvc-weights` volume; later
cold starts take ~30-60 s and warm calls a few seconds per 30 s of audio.
