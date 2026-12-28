# Minimal OLD-only complementary archive

Staged archive: `/private/tmp/jet_sillage_old_only_20261225.tar`

SHA256: `a17e07f39dcf56381339e5b0700f4a75df5ac68106e7abb3d5040662f72f06b0b0`

Size: 1,318,730,752 bytes

The archive contains the 75 OLD-only category-G paths with no verified local or remote copy. Its source member manifest is `/private/tmp/jet_sillage_old_only_20261225/manifest.json`; the relative member list is `/private/tmp/jet_sillage_old_only_20261225/members.list`.

The archive has not been transferred. After explicit decision to preserve these historical items, run on the Mac:

```bash
scp /private/tmp/jet_sillage_old_only_20261225.tar <jean-zay-host>:<verified-directory>/
scp /private/tmp/jet_sillage_old_only_20261225.tar.sha256 <jean-zay-host>:<verified-directory>/
```

Then run on Jean Zay:

```bash
cd <verified-directory>
shasum -a 256 -c jet_sillage_old_only_20261225.tar.sha256
tar -tf jet_sillage_old_only_20261225.tar > jet_sillage_old_only_20261225.members.txt
```

Return the checksum output, the member listing, and a `STAT.txt` containing the archive size. Local cleanup remains blocked until those reports are reviewed.
