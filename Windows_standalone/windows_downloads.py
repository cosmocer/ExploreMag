"""Windows download callbacks that keep network waits off the Tk thread."""

from concurrent.futures import Future
from queue import Empty, SimpleQueue
from threading import Thread
from urllib.parse import quote, urlencode

import mag_viewer as viewer


class WindowsDownloads:
    def _run_download(self, work, report, finish):
        """Run blocking I/O on a worker and deliver all UI changes on Tk."""
        messages = SimpleQueue()
        result = Future()

        def run():
            try:
                result.set_result(work(messages.put))
            except Exception as error:
                result.set_exception(error)

        def poll():
            while True:
                try:
                    message = messages.get_nowait()
                except Empty:
                    break
                report(message)
            if result.done():
                finish(result)
            else:
                self.root.after(50, poll)

        Thread(target=run, daemon=True).start()
        self.root.after(0, poll)

    def download_and_save_supermag_indices(self):
        if getattr(self, "_index_download_active", False):
            return
        try:
            if self._download_thread is not None and self._download_thread.is_alive():
                raise ValueError("Wait for the current ground-data download to finish.")
            start, end = self._download_query_interval()
            output = self.indices_output_file_var.get().strip()
            if not output:
                raise ValueError("Choose an output NetCDF filename for the indices.")
            logon = self.logon_var.get().strip()
            if not logon:
                raise ValueError("Enter your SuperMAG logon before downloading indices.")
            extent = int((end - start).total_seconds())
            if extent <= 0:
                raise ValueError("End time must be later than start time.")
        except ValueError as error:
            self.status_var.set("SuperMAG-index download/save failed.")
            viewer.messagebox.showerror("SuperMAG indices", str(error), parent=self.root)
            return

        query = urlencode({
            "start": start.strftime("%Y-%m-%dT%H:%M"),
            "extent": f"{extent:012d}",
            "logon": logon,
        })
        requested = quote(",".join(self.SUPERMAG_INDEX_KEYS), safe=",")
        url = f"{viewer.BASE_URL}indices.php?fmt=json&python&nohead&{query}&indices={requested}"

        def download(report):
            for attempt in range(1, 4):
                report(f"Downloading all SuperMAG indices (attempt {attempt}/3)…")
                try:
                    raw = viewer._open_supermag_url(url, timeout=180)
                    return self._decode_supermag_indices_response(raw)
                except Exception:
                    if attempt == 3:
                        raise
                    viewer._wait_for_retry(2.0 * attempt)

        def finish(result):
            self.progress.stop()
            self.progress.configure(mode="determinate")
            self.progress_var.set(0)
            self._index_download_active = False
            self.download_button.state(["!disabled"])
            self._layout.index_download_button.state(["!disabled"])
            self._layout.custom_supermag_button.state(["!disabled"])
            try:
                times, index_data = result.result()
                self._last_supermag_indices = (start, end, times, index_data)
                saved = self._save_supermag_indices_netcdf(output, times, index_data, start, end)
            except Exception as error:
                self.status_var.set("SuperMAG-index download/save failed.")
                viewer.messagebox.showerror(
                    "SuperMAG indices", viewer.summarize_supermag_api_error(error), parent=self.root
                )
                return
            self.indices_output_file_var.set(str(saved))
            self._supermag_indices_file = saved
            self.progress_var.set(100)
            self.status_var.set(f"Saved {len(times)} SuperMAG-index samples: {saved}")
            viewer.messagebox.showinfo(
                "SuperMAG indices saved",
                f"Saved {len(times)} samples and all requested index variables to:\n\n{saved}",
                parent=self.root,
            )

        self._index_download_active = True
        self.download_button.state(["disabled"])
        self._layout.index_download_button.state(["disabled"])
        self._layout.custom_supermag_button.state(["disabled"])
        self.progress.configure(mode="indeterminate")
        self.progress.start()
        self._run_download(download, self.status_var.set, finish)

    def search_substorm_list(self):
        if getattr(self, "_substorm_download_active", False):
            return
        time_range = self._parse_substorm_search_range()
        if time_range is None:
            return
        start, end = time_range
        techniques = self._selected_substorm_techniques()
        logon = self.logon_var.get().strip()
        if not logon:
            viewer.messagebox.showerror(
                "Substorm download", "Enter a SuperMAG logon id first.", parent=self.substorm_window
            )
            return

        def download(report):
            downloaded, failures = [], []
            for number, (name, code) in enumerate(techniques, start=1):
                report(f"Downloading {name} ({number}/{len(techniques)})…")
                try:
                    events = viewer.fetch_substorm_events(start, end, logon, code)
                except Exception as error:
                    failures.append(f"{name}: {viewer.summarize_supermag_api_error(error)}")
                    continue
                downloaded.extend(event for event in events if start <= event.onset <= end)
            return downloaded, failures

        def finish(result):
            self._substorm_download_active = False
            try:
                downloaded, failures = result.result()
            except Exception as error:
                self.substorm_status_var.set("Substorm download failed.")
                viewer.messagebox.showerror(
                    "Substorm download", str(error), parent=self.substorm_window
                )
                return
            added = self._merge_substorm_results(downloaded)
            located = sum(event.has_geographic_location for event in downloaded)
            source_count = len({
                self._substorm_source_category(event.source)
                for event in self._substorm_search_results
            })
            self.substorm_status_var.set(
                f"Added {added} new record(s); {len(self._substorm_search_results)} total "
                f"from {source_count} list(s). {located} downloaded record(s) include GLat/GLon."
            )
            if failures:
                viewer.messagebox.showwarning(
                    "Substorm download",
                    "Some selected lists could not be downloaded:\n\n" + "\n\n".join(failures),
                    parent=self.substorm_window,
                )

        self._substorm_download_active = True
        self._run_download(download, self.substorm_status_var.set, finish)
