# RepWise studio frontend

The web frontend uses HTML, CSS and JavaScript, with Three.js for a
real 3D scene and Vite for local development and production builds.

From `app`, using Node.js 20.19 or newer:

```powershell
npm install
npm run dev
```

Open the local address printed by Vite, normally http://127.0.0.1:5173.

```powershell
npm run build
npm run preview
```

The production build is written to `dist/`. The model and JavaScript are
served locally; no external model/CDN/font requests are needed at runtime.
The Three.js renderer is loaded separately so the interface appears before
the model finishes loading.

Implemented controls: mouse orbit and zoom, front/back views, reset, auto
rotation, keyboard rotation/zoom, warm/neutral lighting, and accessible preview
and settings dialogs. On phones, one finger scrolls the page and two fingers
control the model; front/back buttons are also available. Reduced-motion
preferences pause rotation and remove camera transitions. Rendering pauses
when hidden or off screen and stops when the camera is idle. A failed WebGL
context or missing asset leaves the layout and dialogs usable.

## Account sign-in

Start the backend from the repository root in a separate terminal:

```powershell
python -m uvicorn src.api.main:app --reload
```

Use the full name and password of an existing RepWise account, or choose
**New here? Create an account**. Registration checks password confirmation and
uses `/api/v1/auth/register`; its returned token signs the new user in
immediately so they can set up their profile.

The browser sends `/api` requests through Vite's same-origin proxy to
`REPWISE_API_URL` in the root `.env`, defaulting to `http://127.0.0.1:8000`.
Restart Vite after changing that setting. The same proxy is configured for
`npm run preview`. A production deployment must route `/api` to FastAPI on
the same origin; Vite's development proxy is not part of the built files.
No backend secret is exposed through `VITE_*` settings or the browser bundle.

The login form uses `/api/v1/auth/login`. Tab-scoped session storage retains
the bearer token and public account identity across reloads, never passwords.
Reloading verifies the token through `/api/v1/auth/me` before showing a saved
identity. Expired or rejected sessions return to login. Sign-out clears local
session state; it does not revoke the backend JWT, which expires normally.
If session storage is unavailable, sign-in works in memory for the current page.

## Training profile

After sign-in, the studio loads the account's profile through the existing
authenticated `GET /api/v1/students/{student_id}/profile` route. A missing
profile opens the way to setup; a connection error offers a retry instead.
Choose **Set up your profile** for a three-step form: experience and goal,
available days and session duration, then equipment and optional preferences.
Saving uses the existing `PUT` route and stores the profile in the backend
database. Reloading restores it; **Edit training profile** or **Training profile**
in the account menu reopens the editor. Closing without saving keeps the draft
while signed in on the current page. Sign-out clears the profile and draft
from the interface. Profiles are not stored in browser storage.

## Active program and drafts

Signing in loads `GET /api/v1/students/{student_id}/plans/current`. Only an
explicitly active record is accepted; JSON `null` displays the no-active-program
state. A newer draft or archived plan never becomes the current program.
The active card opens the full workout view, with exercises, sets, repetitions,
rest, equipment, coaching notes, assumptions, safety guidance, sources and
recorded feedback.

Recent drafts load separately through `GET .../plans?status=draft&limit=20`.
**Preview draft** opens a clearly labelled preview without changing the active
card or database. **View your plan** returns to the active program. Draft
activation continues through the existing approval workflow (API/Streamlit);
there is no activation shortcut in the web frontend. **Refresh programs**
reloads both views, including changes made through other clients. Sign-out
clears the active program and all draft previews.

## Generate a plan

Choose **Create a new plan**, or use the request form below the studio. A saved
profile is required. Enter a training focus, choose a workout count within your
available days, and optionally add constraints (one per line, up to ten) or
instructions for changing your latest plan. The existing authenticated
`POST /api/v1/students/{student_id}/plans` route runs retrieval, generation,
validation and persistence for one week. A successful response opens the saved
plan immediately. Failed or declined requests keep the previous plan and draft.

Generation uses the backend's configured Ollama models and corpus; these
services must be available. The interface shows elapsed time and blocks
duplicate submissions while waiting. Generation requests allow up to 15
minutes; the Vite proxy allows 16 minutes. Restart Vite after updating its
configuration. If a connection is lost, refresh the saved plan before retrying:
the backend may still finish and save it. Signing out stops waiting in the
browser and clears the draft; it does not cancel generation on the backend.

The client also includes workout feedback and logging, assistant requests,
pending and past approval decisions, saved memory facts, nearby-place maps,
travel routes, Google Calendar status, account deletion, and microphone
dictation. Data comes from the authenticated API; the interface does not invent
active programs or route results. The Streamlit app remains the reference local
UI and exposes additional system diagnostics in `../genai_app/`.

The model's source and licence are recorded in `public/models/README.md`.
