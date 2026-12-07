export default function(component) {
    const data = component.data;
    const send = component.setStateValue;
    let video = null;
    let lastSecond = Math.floor(data.seconds || 0);

    function report(force) {
        if (data.finished || data.stopping) return;
        if (!video || video.seeking || !Number.isFinite(video.duration)) return;
        const second = Math.floor(video.currentTime);
        if (!force && second === lastSecond) return;
        lastSecond = second;
        send("playback", {
            seconds: video.currentTime,
            duration: video.duration,
            paused: video.paused,
            ended: video.ended,
            error: ""
        });
    }

    function update() {
        if (!video.seeking) {
            const watched = Number(video.dataset.watched || 0);
            video.dataset.watched = Math.max(watched, video.currentTime);
        }
        report(false);
    }

    function change() { report(true); }
    function normalSpeed() { video.playbackRate = 1; }
    function seeking() {
        // Do not skip ahead to footage the monitor has not watched.
        const watched = Number(video.dataset.watched || 0);
        if (video.currentTime > watched + 0.5) video.currentTime = watched;
    }
    function failed() {
        send("playback", {seconds: 0, duration: 0, paused: true, ended: false,
            error: "This browser cannot play this recording. Try an H.264 MP4 copy."});
    }
    function detach() {
        if (!video) return;
        video.removeEventListener("timeupdate", update);
        video.removeEventListener("loadedmetadata", change);
        video.removeEventListener("play", change);
        video.removeEventListener("pause", change);
        video.removeEventListener("ended", change);
        video.removeEventListener("seeking", seeking);
        video.removeEventListener("ratechange", normalSpeed);
        video.removeEventListener("error", failed);
    }
    function attach() {
        // Evidence replay has its own player and must not drive the monitor.
        const player = document.querySelector(".st-key-monitor_feed video");
        if (!player || player === video) return;
        detach();
        video = player;
        if (video.dataset.monitorRun !== data.run_id) {
            video.dataset.monitorRun = data.run_id;
            video.dataset.watched = data.seconds || 0;
            video.currentTime = data.seconds || 0;
        }
        video.playbackRate = 1;
        video.addEventListener("timeupdate", update);
        video.addEventListener("loadedmetadata", change);
        video.addEventListener("play", change);
        video.addEventListener("pause", change);
        video.addEventListener("ended", change);
        video.addEventListener("seeking", seeking);
        video.addEventListener("ratechange", normalSpeed);
        video.addEventListener("error", failed);
        if (data.stopping || data.finished) video.pause();
        if (video.error) failed();
        else if (!data.has_clock || (video.ended && !data.ended)) report(true);
    }
    attach();
    const timer = setInterval(attach, 250);
    return function() { clearInterval(timer); detach(); };
}
