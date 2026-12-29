"""Published source integrity and authorized V1 proof files, pinned before image import."""

REVISION = "d76ee50a63fad81cfdbe576416757d7c2091ed50"
UBUNTU_SHA = "8e24c5a5a1ef5a5113755b33ed12164fc37ce8fbbd35d1c7dba81bf950d53d00"
PREFLIGHT_SHA = "9268f2ab780ac2fa50e716109fbdfdea690d4ae991cf32c6ecb32975b2dfdbc9"
PREFIX_SHA = "73de273abb4789fc8c49974510853fa8c2c2e3d1b7fd4f294ab57d77c57000a9"
# Name, expected row count, exact frame SHA list digest, 128-bit dHash list digest.
V1_VISUALS = (
    ("agentnet", 59607, "7c7e1e3e2c94bad98a0ee8f2c5ca0441b5a31bce6f72cfc0c007a9a21cca7c27",
     "9c0d5a754e095609b004dca56c04544a86a26f7763bcef7a04de0913144dd6b3"),
    ("video", 71964, "ad61bd171239e67f0ae6b7b1067c15c02a056e658455a7ba74574c99b6cc8269",
     "5f853c07e07ab3444d420b1033f22731fb267f2048ac686969a280799df36fe5"),
)
# Official LFS object digests from the locally pinned revision's file inventory.
VOLUMES = (
    ("images.z01", 5368709120, "19dec7915b8291e02a5f880abb2a0fbe72ce4daeb3af8c89b43af48c8c818365"),
    ("images.z02", 5368709120, "74fc9468b396baea4e4671188bfe0de5c9f220f4564cd8fc11d4dcdaba761b74"),
    ("images.z03", 5368709120, "b590dbee771980453702e11168e4f7cb537e761f95fe0f6921d43cf5dddb9b68"),
    ("images.z04", 5368709120, "24cf756b5c3e94225cf355637a622b2c9c246166342aa8e29465949610d1b9e8"),
    ("images.z05", 5368709120, "ffe80053555722b11bfac90b92517f215b25e72bda85f80a943d709d066ccdc3"),
    ("images.z06", 5368709120, "9f8174b5bc5fb1bb3f33b512ade7d1bacd40f813831514ec727d5833aaf60adf"),
    ("images.z07", 5368709120, "68416fc9a5f86398499809bc65c668db0ce05ad693e0eb82b20547a3f350150f"),
    ("images.z08", 5368709120, "186e3a15af9fe0c640a2c97e1ca4c5bf8cb7af9cef06ecfc66bb78d106991fcc"),
    ("images.z09", 5368709120, "c21d8d1463637dc4ec0388ee12de55517fca0d1fd46a0a2059b686f40d1cc2cc"),
    ("images.z10", 5368709120, "ff8e2dd62c9557c7d54fb6037c75ee491156465f23f2d4677f65529e18b72ca3"),
    ("images.z11", 5368709120, "9a79e1868ce130aaf55fed4759394cacec85b32e3d9a3795a5d35c423d94dd9f"),
    ("images.z12", 5368709120, "2cfc0f9c7df079c4a84334e04f472c98008d3e3a7a10b5235e61ad51f8d85198"),
    ("images.z13", 5368709120, "c8f05125b90ad478a326d15b08fd970b1c8f27457dffc7bacd07b4c24e57f7ea"),
    ("images.zip", 3727419649, "1c9160150293074a0e449894001a1d1c21b7382ad4c126f5f5b7d8f9ce0fef85"),
)
