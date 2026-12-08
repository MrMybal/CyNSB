# Documentation sources

The human manual is authored in `manual/en` and `manual/fr`. Both languages use the same page IDs and explicit anchors. Increment the English `revision` when its meaning changes and update the French `sourceRevision` after translating the change.

The local archive in `vendor/` contains the official CyDoc checkout's built **0.2.0** package. CyDoc is not installed from an unrelated npm package of the same name. The archive retains CyDoc's license and upstream guides.

With Node.js 22 or later, from this directory:

```sh
npm ci
npm run build
npm run check
```

Both build and check generate `../Documentation/`. Open `../Documentation/Documentation.html` directly in a browser and distribute the whole `Documentation/` directory. Do not edit generated reader files. No documentation server or Node.js runtime is needed by readers.

Keep private verification records in `internal/`, which is ignored by Git and excluded from the manual. CyNSB has no GUI help button to bind; integrations can open `Documentation.html#/en/overview` or `Documentation.html#/fr/overview` using a properly encoded local file URL.
