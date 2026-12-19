#!/usr/bin/env bash
# Endurecimiento de memoria a nivel de sistema (Bloque B) para 15 GiB RAM + 8 GiB VRAM:
#   B1) Acota zram0 a 4 GiB (evita que 10+ GiB de pesos EXL3 incompresibles agoten la RAM física),
#       crea un swapfile de emergencia de 12 GiB en NVMe sobre subvolumen Btrfs dedicado (@swap)
#       con prioridad 10 (por debajo de zram0 pri=100, compatible con Snapper) y ajusta vm.swappiness=60.
#   B2) Detiene y deshabilita ollama.service ocioso (~466-759 MiB RAM recuperados en cada arranque).
#
# Uso: sudo /home/victor/develop/desarrollo-local/scripts/setup_memory_hardening.sh

set -euo pipefail

if [ "${EUID:-$(id -u)}" -ne 0 ]; then
    echo "[x] Este script requiere privilegios de root. Ejecuta:" >&2
    echo "    sudo $0" >&2
    exit 1
fi

SWAP_SIZE="${SWAP_SIZE:-12G}"
SWAP_PRIO="${SWAP_PRIO:-10}"
ZRAM_MB="${ZRAM_MB:-4096}"
SWAP_MOUNT="/swap"
SWAP_FILE="${SWAP_MOUNT}/swapfile"
SWAP_SUBVOL="@swap"

echo "=== [B2] Deteniendo y deshabilitando ollama.service ==="
if systemctl list-unit-files ollama.service >/dev/null 2>&1; then
    systemctl disable --now ollama.service || true
    echo "[OK] ollama.service deshabilitado."
else
    echo "[*] ollama.service no está instalado."
fi

echo
echo "=== [B1] Configurando swapfile de emergencia ${SWAP_SIZE} en Btrfs (${SWAP_SUBVOL} -> ${SWAP_MOUNT}) ==="
ROOT_DEV="$(findmnt -n -o SOURCE / | sed 's/\[.*\]$//')"
ROOT_FSTYPE="$(findmnt -n -o FSTYPE /)"
ROOT_UUID="$(blkid -s UUID -o value "$ROOT_DEV")"

if [ "$ROOT_FSTYPE" != "btrfs" ]; then
    echo "[x] Raíz no es btrfs ($ROOT_FSTYPE); revisa manualmente antes de crear el swapfile." >&2
    exit 1
fi

echo "[*] Dispositivo raíz: $ROOT_DEV (UUID=$ROOT_UUID, fstype=$ROOT_FSTYPE)"

# 1. Crear subvolumen @swap en la raíz real (subvolid=5) si no existe todavía.
TMP_MNT="$(mktemp -d /tmp/btrfs-top.XXXXXX)"
cleanup() {
    mountpoint -q "$TMP_MNT" && umount "$TMP_MNT" || true
    rmdir "$TMP_MNT" 2>/dev/null || true
}
trap cleanup EXIT

mount -o subvolid=5 "$ROOT_DEV" "$TMP_MNT"
if [ ! -d "$TMP_MNT/$SWAP_SUBVOL" ]; then
    echo "[*] Creando subvolumen Btrfs $SWAP_SUBVOL..."
    btrfs subvolume create "$TMP_MNT/$SWAP_SUBVOL"
else
    echo "[*] Subvolumen $SWAP_SUBVOL ya existe."
fi
umount "$TMP_MNT"

# 2. Montar @swap en /swap (aislado de snapshots de Snapper en /@).
mkdir -p "$SWAP_MOUNT"
if ! mountpoint -q "$SWAP_MOUNT"; then
    mount -o "subvol=/${SWAP_SUBVOL},defaults,noatime" "$ROOT_DEV" "$SWAP_MOUNT"
fi

# 3. Crear swapfile Btrfs nativo (desactiva CoW y compresión automáticamente).
if [ ! -f "$SWAP_FILE" ]; then
    echo "[*] Creando ${SWAP_FILE} (${SWAP_SIZE}) con btrfs filesystem mkswapfile..."
    btrfs filesystem mkswapfile --size "$SWAP_SIZE" --uuid clear "$SWAP_FILE"
else
    echo "[*] ${SWAP_FILE} ya existe."
fi

# 4. Activar swapfile primero (así nunca falta swap al redimensionar zram0).
if ! swapon --show=NAME --noheadings | grep -qx "$SWAP_FILE"; then
    swapon -p "$SWAP_PRIO" "$SWAP_FILE"
    echo "[OK] Swapfile activado con pri=${SWAP_PRIO}."
else
    echo "[*] ${SWAP_FILE} ya estaba activo."
fi

# 5. Persistir en /etc/fstab de forma idempotente (respaldo previo).
cp -n /etc/fstab /etc/fstab.bak-asistenteiacode 2>/dev/null || true
if ! grep -qE "[[:space:]]${SWAP_MOUNT}[[:space:]]+btrfs" /etc/fstab; then
    printf 'UUID=%s %s btrfs subvol=/%s,defaults,noatime 0 0\n' \
        "$ROOT_UUID" "$SWAP_MOUNT" "$SWAP_SUBVOL" >> /etc/fstab
    echo "[OK] Añadido montaje ${SWAP_MOUNT} a /etc/fstab."
fi
if ! grep -qE "^${SWAP_FILE}[[:space:]]+" /etc/fstab; then
    printf '%s none swap defaults,pri=%s 0 0\n' "$SWAP_FILE" "$SWAP_PRIO" >> /etc/fstab
    echo "[OK] Añadido ${SWAP_FILE} (pri=${SWAP_PRIO}) a /etc/fstab."
fi

# 6. Acotar zram0 a 4 GiB para que los excesos reales desborden al NVMe (y no estrangulen la RAM física).
echo "[*] Configurando /etc/systemd/zram-generator.conf (zram-size = ${ZRAM_MB} MiB, pri=100)..."
cat > /etc/systemd/zram-generator.conf <<EOF
# Generado por asistenteiacode/setup_memory_hardening.sh
# Acota zram0 a ${ZRAM_MB} MiB para que el exceso de memoria (p. ej. LLM + Emulador + Gradle)
# desborde al swapfile NVMe (/swap/swapfile, pri=${SWAP_PRIO}) en lugar de agotar la RAM física.
[zram0]
compression-algorithm = zstd
zram-size = ${ZRAM_MB}
swap-priority = 100
fs-type = swap
EOF

# 7. Ajustar vm.swappiness=60 (evita que el kernel expulse pesos EXL3 calientes a swap prematuramente).
echo "[*] Configurando /etc/sysctl.d/99-llm-memory.conf (vm.swappiness = 60)..."
cat > /etc/sysctl.d/99-llm-memory.conf <<'EOF'
# Generado por asistenteiacode/setup_memory_hardening.sh
vm.swappiness = 60
EOF
sysctl -w vm.swappiness=60 >/dev/null

# Aplicar el nuevo tamaño de zram0 ahora mismo si hay suficiente RAM+swapfile libre.
if systemctl list-unit-files systemd-zram-setup@zram0.service >/dev/null 2>&1; then
    echo "[*] Reconfigurando zram0 en vivo a ${ZRAM_MB} MiB..."
    systemctl daemon-reload
    systemctl restart systemd-zram-setup@zram0.service || echo "[!] zram0 se aplicará a ${ZRAM_MB} MiB en el próximo reinicio."
fi

echo
echo "=== Verificación final ==="
swapon --show
zramctl
free -h
sysctl vm.swappiness
systemctl is-active ollama.service 2>/dev/null || echo "ollama.service: inactive"
echo "[OK] Endurecimiento de sistema completado."
