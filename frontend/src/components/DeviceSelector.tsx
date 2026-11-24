import React from 'react';
import { Video } from 'lucide-react';

export interface DeviceSelectorProps {
  devices: MediaDeviceInfo[];
  selectedDeviceId: string | null;
  onSelectDevice: (deviceId: string) => void;
  disabled?: boolean;
  className?: string;
}

export const DeviceSelector: React.FC<DeviceSelectorProps> = ({
  devices,
  selectedDeviceId,
  onSelectDevice,
  disabled = false,
  className = '',
}) => {
  const handleChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const deviceId = e.target.value;
    if (deviceId) {
      onSelectDevice(deviceId);
    }
  };

  return (
    <div className={`device-selector flex items-center space-x-2 text-sm ${className}`} data-testid="device-selector-container">
      <label htmlFor="camera-select" className="text-slate-400 flex items-center space-x-1.5 text-xs font-medium">
        <Video className="w-3.5 h-3.5 text-slate-400" />
        <span>Camera:</span>
      </label>
      <select
        id="camera-select"
        value={selectedDeviceId || (devices[0]?.deviceId ?? '')}
        onChange={handleChange}
        disabled={disabled || devices.length === 0}
        aria-label="Select camera device"
        data-testid="device-selector"
        className="bg-slate-800 text-slate-200 border border-slate-700 rounded-lg px-2.5 py-1 text-xs focus:outline-none focus:ring-2 focus:ring-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer max-w-xs truncate"
      >
        {devices.length === 0 ? (
          <option value="" disabled>
            No video devices detected
          </option>
        ) : (
          devices.map((device, index) => {
            // T-01-04: XSS Sanitization: device labels are bound strictly as JSX text children
            // preventing any HTML injection or execution from malicious device names.
            const displayLabel = device.label && device.label.trim().length > 0
              ? device.label
              : `Camera ${index + 1}`;

            return (
              <option key={device.deviceId || `device-${index}`} value={device.deviceId}>
                {displayLabel}
              </option>
            );
          })
        )}
      </select>
    </div>
  );
};
