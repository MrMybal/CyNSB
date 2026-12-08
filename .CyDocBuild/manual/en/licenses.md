---
id: licenses
title: Licenses
description: CyNSB licensing and the roles of runtime, optional and documentation dependencies.
section: Reference
order: 9
revision: 1
---

## CyNSB {#cynsb}

CyNSB is distributed under the MIT license. Keep its copyright and permission notice when redistributing the software or substantial portions of it. The repository's `LICENSE` file contains the full terms.

## Components {#components}

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL](https://github.com/MrMybal/CyNNL), required 0.4.0 | [MIT](assets/licenses/CyNNL.txt) | CPU training/inference and optional Vulkan backend |
| [doctest](https://github.com/doctest/doctest) | [MIT](assets/licenses/doctest.txt) | Test builds only |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [MIT / Apache-2.0 notices](https://github.com/KhronosGroup/Vulkan-Headers/tree/main/LICENSES) | Optional Vulkan build headers through CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](assets/licenses/volk.txt) | Optional Vulkan loader through CyNNL |
| [Slang](https://github.com/shader-slang/slang) | [License and component notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | Build-time shader compiler, unused by CPU-only builds |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](assets/licenses/CyDoc.txt) | Manual generation and distributed reader |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT notices](assets/licenses/THIRD-PARTY.txt) | Documentation compilation, highlighting and bundling |

This table is an index. Preserve the full notices distributed with each dependency and any separately licensed subcomponents. Documentation tools do not introduce a C++ runtime dependency. The reader's license does not replace CyNSB's license.
