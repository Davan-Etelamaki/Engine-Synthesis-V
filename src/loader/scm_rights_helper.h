#ifndef ES_SCM_RIGHTS_HELPER_H
#define ES_SCM_RIGHTS_HELPER_H

#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/vfs.h>
#include <unistd.h>

static inline int es_is_fuse_fs(const char* path) {
    if (!path || !path[0]) return 0;
    struct statfs st;
    if (statfs(path, &st) != 0) return 0;
    return ((unsigned long)st.f_type == 0x65735546UL) ? 1 : 0;
}

static inline int es_unix_listen(const char* path) {
    if (!path || !path[0]) return -1;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) {
        close(fd);
        return -2;
    }
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    unlink(path);
    if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -3;
    }
    chmod(path, 0600);
    if (listen(fd, 16) != 0) {
        close(fd);
        unlink(path);
        return -4;
    }
    return fd;
}

static inline int es_unix_connect(const char* path) {
    if (!path || !path[0]) return -1;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) {
        close(fd);
        return -2;
    }
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -3;
    }
    return fd;
}

static inline int es_unix_accept(int listen_fd) {
    for (;;) {
        int cfd = accept(listen_fd, NULL, NULL);
        if (cfd >= 0) return cfd;
        if (errno == EINTR) continue;
        return -1;
    }
}

static inline int es_scm_send_fd(int sock_fd, const uint8_t* payload, int payload_len, int pass_fd) {
    if (sock_fd < 0 || pass_fd < 0 || !payload || payload_len <= 0) return -1;
    struct iovec iov;
    iov.iov_base = (void*)payload;
    iov.iov_len = (size_t)payload_len;

    union {
        char buf[CMSG_SPACE(sizeof(int))];
        struct cmsghdr align;
    } u;
    memset(&u, 0, sizeof(u));

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = u.buf;
    msg.msg_controllen = sizeof(u.buf);

    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cmsg), &pass_fd, sizeof(int));

    ssize_t sent;
    do {
        sent = sendmsg(sock_fd, &msg, MSG_NOSIGNAL);
    } while (sent < 0 && errno == EINTR);
    return (sent == (ssize_t)payload_len) ? 0 : -(errno ? errno : 2);
}

static inline int es_scm_recv_fd(int sock_fd, uint8_t* out_payload, int max_payload, int* out_fd) {
    if (sock_fd < 0 || !out_payload || max_payload <= 0 || !out_fd) return -1;
    *out_fd = -1;
    struct iovec iov;
    iov.iov_base = (void*)out_payload;
    iov.iov_len = (size_t)max_payload;

    union {
        char buf[CMSG_SPACE(sizeof(int))];
        struct cmsghdr align;
    } u;
    memset(&u, 0, sizeof(u));

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = u.buf;
    msg.msg_controllen = sizeof(u.buf);

    ssize_t n;
    do {
        n = recvmsg(sock_fd, &msg, 0);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) return -(errno ? errno : 2);

    for (struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != NULL; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
            int fd = -1;
            memcpy(&fd, CMSG_DATA(cmsg), sizeof(int));
            *out_fd = fd;
            break;
        }
    }
    return (int)n;
}

#endif
